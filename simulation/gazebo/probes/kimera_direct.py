"""E15 diagnostic: visual shortlist and strict camera pairs, never confirmations.

A sends a RootSIFT VLAD dictionary and image codes; B requests selected A
views, then verifies each decoded view against its own native RGB-D. No pose
prior, sequence alignment, shared vocabulary training or label input.
"""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import struct

import cv2
import numpy as np

from s3e_replay import ev


WORDS = 32
LIMIT = 48
REQUEST = 8  # uint32 archive index and remaining payload credit
HEADER = 4  # uint32 length, zero for refused evidence
REPLY = 256  # two indices, float64 transform, status and support counters


def rootsift(frame):
    image = cv2.cvtColor(frame['rgb'], cv2.COLOR_BGR2GRAY)
    h, w = image.shape
    if w > 480:
        image = cv2.resize(image, (480, max(1, round(h*480/w))), interpolation=cv2.INTER_AREA)
    _, desc = cv2.SIFT_create(nfeatures=400).detectAndCompute(image, None)
    if desc is None:
        return np.empty((0, 128), np.float32)
    return np.sqrt(desc / np.maximum(desc.sum(axis=1, keepdims=True), 1.))


def codebook(samples):
    """Fixed initialization and five Lloyd updates, sender data only."""
    pool = np.vstack(samples)
    if len(pool) < WORDS:
        return None
    if len(pool) > 4096:
        pool = pool[np.linspace(0, len(pool)-1, 4096, dtype=int)]
    centres = pool[np.linspace(0, len(pool)-1, WORDS, dtype=int)]
    for _ in range(5):
        _, ix = cv2.batchDistance(pool, centres, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1)
        for k in range(WORDS):
            group = pool[ix.ravel() == k]
            if len(group):
                centres[k] = group.mean(axis=0)
    return centres.astype('<f2').tobytes()


def descriptor(desc, centres):
    residuals = np.zeros_like(centres)
    if len(desc):
        _, ix = cv2.batchDistance(desc, centres, cv2.CV_32F, normType=cv2.NORM_L2SQR, K=1)
        np.add.at(residuals, ix.ravel(), desc - centres[ix.ravel()])
    residuals /= np.maximum(np.linalg.norm(residuals, axis=1, keepdims=True), 1e-8)
    signed = np.sign(residuals) * np.sqrt(np.abs(residuals))
    return np.rint(127 * signed.ravel()).astype(np.int8)


def unit(codes):
    matrix = np.asarray(codes, dtype=np.float32)
    return matrix / np.maximum(1., np.linalg.norm(matrix, axis=1, keepdims=True))


def shortlist(scores):
    """Mutual nearest first, then fill from directional bests; one use per view."""
    best_a, best_b = scores.argmax(axis=0), scores.argmax(axis=1)
    pairs = {(i, int(j)) for i, j in enumerate(best_b)}
    pairs.update((int(i), j) for j, i in enumerate(best_a))
    order = []
    for i, j in pairs:
        mutual = bool(best_a[j] == i and best_b[i] == j)
        if scores[i, j] > 0:
            order.append((not mutual, -float(scores[i, j]), i, j))
    used_a, used_b = set(), set()
    for unilateral, neg, i, j in sorted(order):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            yield i, j, -neg, not unilateral
            if len(used_a) >= LIMIT:
                return


def encode(frame):
    """E13 quality, one view and no odometry or feature sidecar."""
    meta = dict(id=frame['id'], robot_id=frame['robot_id'], stamp_ns=int(frame['stamp_ns']),
                K=frame['K'].tolist())
    info = json.dumps(meta, separators=(',', ':'), allow_nan=False).encode()
    depth = frame['depth']
    mm = np.rint(np.where((depth > 0) & (depth <= 8.), depth, 0.) * 1000).astype(np.uint16)
    ok, rgb = cv2.imencode('.jpg', frame['rgb'], [cv2.IMWRITE_JPEG_QUALITY, 96])
    valid, z = cv2.imencode('.png', mm)
    if not (ok and valid):
        raise ValueError('Image encoding failed')
    return struct.pack('<II', len(info), rgb.size) + info + rgb.tobytes() + z.tobytes()


def decode(packet):
    n, m = struct.unpack_from('<II', packet)
    frame = json.loads(packet[8:8+n])
    frame['K'] = np.array(frame['K'])
    frame['rgb'] = cv2.imdecode(np.frombuffer(packet, np.uint8, m, 8+n), cv2.IMREAD_COLOR)
    z = cv2.imdecode(np.frombuffer(packet, np.uint8, offset=8+n+m), cv2.IMREAD_UNCHANGED)
    if frame['rgb'] is None or z is None or z.shape != frame['rgb'].shape[:2]:
        raise ValueError('Malformed RGB-D packet')
    frame['depth'] = z.astype(np.float32)/1000.
    return frame


def run(a, b, cap):
    """Blind, budgeted replay; each accepted T maps A optical points into B."""
    if cap < 0:
        raise ValueError('Negative byte cap')
    out = dict(bytes=0, cap=cap, rows=[], attempts=[], failures={}, verifier=dict(ev.VERIFY),
               directory_bytes=0, evidence_bytes=0, control_bytes=0,
               policy=dict(words=WORDS, max_pairs=LIMIT, request=REQUEST, header=HEADER, reply=REPLY))
    if not a or not b:
        return out
    if any(len({f['robot_id'] for f in side}) != 1 for side in (a, b)) or (
            a[0]['robot_id'] == b[0]['robot_id']):
        raise ValueError('Two distinct streams required')
    if any(len({f['id'] for f in side}) != len(side) for side in (a, b)):
        raise ValueError('Duplicate camera ID')
    with ev.worker_settings(len(a)+len(b)), ThreadPoolExecutor(max_workers=3) as pool:
        samples = list(pool.map(rootsift, a))
        book = codebook(samples)
        if book is None:
            return out
        centres = np.frombuffer(book, '<f2').reshape(WORDS, 128).astype(np.float32)
        directory = struct.pack('<I', len(a)) + book + b''.join(
            descriptor(d, centres).tobytes() for d in samples)
        if len(directory) > cap:
            return out
        out['bytes'] = out['directory_bytes'] = len(directory)
        # From here B sees only the directory and requested evidence.
        count, = struct.unpack_from('<I', directory)
        remote = np.frombuffer(directory, '<f2', WORDS*128, 4).reshape(WORDS, 128).astype(np.float32)
        left = np.frombuffer(directory, np.int8, offset=4+remote.size*2).reshape(count, -1)
        right = [descriptor(d, remote) for d in pool.map(rootsift, b)]
        scores = unit(left) @ unit(right).T
        failures = Counter()
        checks = []
        for i, j, sim, mutual in shortlist(scores):
            credit = cap - out['bytes'] - REQUEST - HEADER - REPLY
            if credit <= 0:
                break
            packet = encode(a[i])
            out['bytes'] += REQUEST + HEADER
            out['control_bytes'] += REQUEST + HEADER
            attempt = dict(indices=[i, j], similarity=sim, mutual=mutual)
            out['attempts'].append(attempt)
            if len(packet) > credit:
                attempt['reason'] = 'over_budget'
                continue
            out['bytes'] += len(packet) + REPLY
            out['evidence_bytes'] += len(packet)
            out['control_bytes'] += REPLY
            checks.append((attempt, packet, b[j]))

        def verify(job):
            attempt, packet, target = job
            source = decode(packet)
            return source['id'], ev.geometry.verify_rgbd(source, target, **ev.VERIFY)

        for (attempt, packet, target), (source_id, fit) in zip(checks, pool.map(verify, checks)):
            attempt.update(reason=fit['reason'], payload=len(packet))
            if fit['ok']:
                out['rows'].append(dict(ids=[source_id, target['id']],
                                        T=ev.rigid(fit['T_target_source']).tolist(),
                                        inliers=int(fit['inliers']), rmse=float(fit['rmse'])))
            else:
                failures[fit['reason']] += 1
        out['failures'] = dict(failures)
    return out

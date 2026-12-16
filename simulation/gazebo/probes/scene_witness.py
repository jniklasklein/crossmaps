"""E18: independently check an E17 upright-layout pose using scene texture.

Offline, as in E17. Only sensor archives, local motion and upright locations
enter here. No reference, overlap labels, search ranks or pose updates.
Texture is held out of the upright fit, not independent of sensor/odometry
errors: both use the same local RGB-D streams.
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore
from scipy.spatial import cKDTree

from full_data import file_hash
from full_dense import _Drive
from kimera_trial import images
from mv_roman_landmarks import fit
from paired_metrics import gravity
from paired_objects import read_run
from paired_prepare import ORDER


def _sample(poses):
    """Keep local views by camera translation or direction, not retrieval."""
    ids = [0]
    for i, t in enumerate(poses):
        other = poses[ids[-1]]
        if (np.linalg.norm(t[:3, 3] - other[:3, 3]) >= 2.5
                or t[:3, 2] @ other[:3, 2] <= np.cos(np.deg2rad(25))):
            ids.append(i)
    return np.array(ids)


def _points(frame, pose, sift):
    """Reliable depth at SIFT corners. Keep one point per 16-pixel cell."""
    rgb, z, k = frame
    gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
    keys, desc = sift.detectAndCompute(gray, None)
    if not keys:
        return np.empty((0, 3)), np.empty((0, 128), np.uint8)
    uv = np.array([p.pt for p in keys])
    x, y = np.rint(uv).astype(int).T
    # 3x3 median; require at least five consistent observations, so a
    # single depth near a silhouette cannot assign a feature to a surface.
    h, w = z.shape
    off = np.arange(-1, 2)
    samples = z[np.clip(y[:, None, None] + off[:, None], 0, h-1),
                np.clip(x[:, None, None] + off, 0, w-1)].reshape(len(x), 9)
    depth = np.median(samples, axis=1)
    scatter = np.median(np.abs(samples-depth[:, None]), axis=1)
    keep = (depth >= .4) & (depth <= 10.) & (scatter < .03 + .005 * depth**2)
    # Prefer strong gradients. Ties use the original OpenCV order.
    ids = np.argsort([-p.response for p in keys], kind='stable')
    ids = ids[keep[ids]]
    cell = x[ids]//16 + ((w+15)//16) * (y[ids]//16)
    ids = ids[np.sort(np.unique(cell, return_index=True)[1])[:192]]
    rays = np.column_stack((uv[ids], np.ones(len(ids)))) @ np.linalg.inv(k).T
    xyz = (rays * depth[ids, None]) @ pose[:3, :3].T + pose[:3, 3]
    return xyz, desc[ids].astype(np.uint8)


def _extract(drive):
    store = get_typestore(Stores.ROS1_NOETIC)
    sift = cv2.SIFT_create(nfeatures=1200, contrastThreshold=.025)
    ids = _sample(drive.poses)
    blocks = np.searchsorted(drive.edges, ids + drive.leading, side='right') - 1
    points, codes, frames = [], [], []
    for block in np.unique(blocks):
        row = drive.blocks[block]
        path = drive.folder / row['file']
        if file_hash(path) != row['sha256']:
            raise ValueError('Different camera archive')
        with np.load(path, allow_pickle=False) as data:
            if data['owner'].item() != drive.name:
                raise ValueError('Different sensor owner')
            stamps = data['stamps']
            for idx in ids[blocks == block]:
                j = idx + drive.leading - drive.edges[block]
                if stamps[j] != drive.stamps[idx]:
                    raise ValueError('Mismatched sensor and pose stamps')
                xyz, code = _points(images(store, data, j), drive.poses[idx], sift)
                points.append(xyz)
                codes.append(code)
                frames.append(np.full(len(xyz), idx, np.int32))
    print(drive.name, len(ids), 'sampled views,', sum(map(len, points)),
          'scene points', flush=True)
    return np.vstack(points), np.vstack(codes), np.concatenate(frames)


def _signature(job):
    # index.json pins the motion, track archive and raw manifest; _Drive
    # checks the files against these hashes. Bump v1 if extraction changes.
    return json.dumps(['scene-texture-v1', cv2.__version__,
                       {n: file_hash(job/'data'/n/'index.json') for n in ORDER}],
                      sort_keys=True)


def _digest(signature, arrays):
    digest = sha256(signature.encode())
    for key, arr in sorted(arrays.items()):
        digest.update(str((key, arr.shape, arr.dtype.str)).encode())
        digest.update(np.ascontiguousarray(arr))
    return digest.hexdigest()


def _load(job, cache):
    signature = _signature(job)
    drives = [_Drive(job/'raw', job/'data', n) for n in ORDER]
    names = [name+'_'+field for name in ORDER for field in ('xyz', 'desc', 'index')]
    if cache is not None and cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if data['inputs'].item() != signature:
                raise ValueError('Scene cache from another archive')
            arrays = {key: data[key] for key in names}
            if data['digest'].item() != _digest(signature, arrays):
                raise ValueError('Modified scene cache')
            return arrays
    previous = cv2.getNumThreads()
    cv2.setNumThreads(1)
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            arrays = dict(zip(names, (v for group in pool.map(_extract, drives) for v in group)))
    finally:
        cv2.setNumThreads(previous)
    if cache is not None:
        with cache.open('xb') as f:
            np.savez(f, inputs=signature, digest=_digest(signature, arrays), **arrays)
    return arrays


class _Bank:
    """Local observations in the same levelled frame as the layout seed."""
    def __init__(self, xyz, descriptors, index):
        self.xyz = xyz
        self.tree = cKDTree(xyz)
        code = descriptors.astype(np.float32)
        self.root = np.sqrt(code / np.maximum(1., code.sum(axis=1, keepdims=True)))
        self.index = index


def _banks(run, xyz, desc, index):
    """E17 15 m radius; exclude potential fit contributors on *either* side."""
    centres = run['centres']
    stamps = np.asarray(run['stamps'])[index]
    for i, c in enumerate(centres):
        lo = centres[i-1]['t'] - 50*10**9 if i else -np.inf
        hi = centres[i+1]['t'] + 50*10**9 if i+1 < len(centres) else np.inf
        selected = np.flatnonzero((stamps >= lo) & (stamps <= hi))
        pose = gravity(c['body'])
        local = (xyz[selected] - pose[:3, 3]) @ pose[:3, :3]
        keep = np.sum(local**2, axis=1) < 15**2
        if c['objects']:
            tracks = cKDTree([obj['xy'] for obj in c['objects']])
            # Width of the largest accepted upright component is 0.8 m;
            # allow another 0.2 m around its centre for tracking error.
            keep &= tracks.query(local[:, :2], distance_upper_bound=.6)[0] >= .6
        yield c['key'], _Bank(local[keep], desc[selected[keep]], index[selected[keep]])


def _spaced(a, b, scores):
    """One vote per neighbourhood in *both* maps, strongest texture first."""
    ids = []
    keep = np.ones(len(a), bool)
    for i in np.argsort(-scores, kind='stable'):
        if keep[i]:
            ids.append(i)
            keep &= ((np.sum((a-a[i])**2, axis=1) >= .75**2) &
                     (np.sum((b-b[i])**2, axis=1) >= .75**2))
    return np.array(ids, dtype=int)


def _distinctive(target, source, a, b):
    """Global reciprocal RootSIFT match, not a local crop's best corner.

    The seed's window prunes work only: a global mutual nearest match
    passing the 75 cm gate must also be mutual inside that window. Never
    prune the gallery used to test the winner and its distinct runner-up.
    """
    def direction(bank, query, i, j):
        dots = query.root[j] @ bank.root.T
        winner = dots.argmax(axis=1)
        keep = np.flatnonzero(winner == i)
        ok = np.zeros(len(i), bool)
        if len(keep):
            scores = dots[keep]
            top = scores[np.arange(len(keep)), i[keep]]
            # Sibling detections of the same physical patch are not rivals.
            close = bank.tree.query_ball_point(bank.xyz[i[keep]], .75)
            for row, neighbours in enumerate(close):
                scores[row, neighbours] = -np.inf
            runner = scores.max(axis=1)
            ok[keep] = (np.isfinite(runner) & (runner < np.minimum(1., top))
                        & ((1-top) <= .85**2 * (1-runner)))
        return ok

    first = np.flatnonzero(direction(target, source, a, b))
    return first[direction(source, target, b[first], a[first])] if len(first) else first


def _consensus(x, y):
    """Find a long-baseline SE2 model from texture alone; no seed tie-break."""
    i, j = np.triu_indices(len(x), 1)
    dx, dy = x[j]-x[i], y[j]-y[i]
    keep = (np.linalg.norm(dx, axis=1) >= 4) & (np.linalg.norm(dy, axis=1) >= 4)
    if not keep.any():
        return np.empty(0, int)
    i, j = i[keep], j[keep]
    # 2D rotations are unit complex numbers. Score every separated pair.
    to_c = lambda z: z[:, 0] + 1j * z[:, 1]
    x, y = to_c(x), to_c(y)
    rotation = (y[j]-y[i]) / (x[j]-x[i])
    rotation /= np.abs(rotation)
    shift = ((y[j]+y[i]) - rotation*(x[j]+x[i])) / 2
    distance = np.abs(rotation[:, None]*x + shift[:, None] - y)
    inlier = distance <= .30
    count = inlier.sum(axis=1)
    # Prefer smaller residuals for equal support.
    best = np.lexsort((np.sum(inlier*distance**2, axis=1), -count))[0]
    return np.flatnonzero(inlier[best])


def _test(target, source, pose):
    moved = source.xyz @ pose[:3, :3].T + pose[:3, 3]
    # Spatial radius is an association search, not proof: require
    # discriminative local texture plus a long independent metric baseline.
    close = target.tree.sparse_distance_matrix(cKDTree(moved), .75, output_type='ndarray')
    if len(close) < 4:
        return (dict(ok=False, reason='no_overlap'),)*2
    a, b = close['i'], close['j']
    similarity = np.einsum('ij,ij->i', target.root[a], source.root[b])
    ids = np.flatnonzero(similarity >= .9)
    if len(ids) < 4:
        return (dict(ok=False, reason='texture'),)*2
    # Nearest descriptor must be mutual within the pose window. Equal best
    # matches share an endpoint and cannot both survive spatial suppression.
    for ix, bank in ((a, target), (b, source)):
        best = np.zeros(len(bank.xyz), np.float32)
        np.maximum.at(best, ix, similarity)
        ids = ids[similarity[ids] == best[ix[ids]]]
    a, b, similarity = a[ids], b[ids], similarity[ids]
    ids = _spaced(target.xyz[a], source.xyz[b], similarity)
    basic = _supported(target, source, pose, a[ids], b[ids])
    if len(a) < 4:
        return basic, dict(ok=False, reason='mutual')
    ids = _distinctive(target, source, a, b)
    if len(ids) < 4:
        return basic, dict(ok=False, reason='ambiguous')
    ids = ids[_spaced(target.xyz[a[ids]], source.xyz[b[ids]], similarity[ids])]
    a, b = a[ids], b[ids]
    support = _consensus(source.xyz[b, :2], target.xyz[a, :2])
    return basic, _supported(target, source, pose, a[support], b[support])


def _supported(target, source, pose, a, b):
    nr = len(a)
    if nr < 4:
        return dict(ok=False, reason='separation', patches=nr)
    if min(len(np.unique(target.index[a])), len(np.unique(source.index[b]))) < 2:
        return dict(ok=False, reason='single_view', patches=nr)
    x, y = source.xyz[b, :2], target.xyz[a, :2]
    span = min(np.linalg.norm(v[:, None]-v, axis=-1).max() for v in (x, y))
    if span < 4:
        return dict(ok=False, reason='short_baseline', patches=nr)
    # The texture-only estimate can reject, never replace, the frozen pose.
    r, t = fit(x, y)
    rotation, centre = pose[:2, :2], pose[:2, 3]
    shift = max(np.linalg.norm(t-centre), np.linalg.norm(r.T@t - rotation.T@centre))
    delta = r @ rotation.T
    yaw = abs(np.rad2deg(np.arctan2(delta[1, 0], delta[0, 0])))
    ok = bool(shift <= .65 and yaw <= 3.)
    return dict(ok=ok, reason='supported' if ok else 'disagreement',
                patches=nr, span_m=float(span), shift_m=float(shift), yaw_deg=float(yaw))


class Witness:
    """Sensor-only texture evidence cached once for the six E17 drives."""
    def __init__(self, job, cache=None):
        job = Path(job)
        raw = _load(job, Path(cache) if cache is not None else None)
        self.banks, self.owners = {}, {}
        for name in ORDER:
            run = read_run(job/'data', name)
            data = [raw[name+'_'+field] for field in ('xyz', 'desc', 'index')]
            for key, bank in _banks(run, *data):
                if key in self.banks:
                    raise ValueError('Duplicate centre key')
                self.banks[key] = bank
                self.owners[key] = name

    def assess_both(self, target_id, source_id, T_target_source):
        """Check a levelled source-to-target transform. No label access."""
        if self.owners[source_id] == self.owners[target_id]:
            raise ValueError('Expected centres from different drives')
        pose = np.asarray(T_target_source, float)
        if (pose.shape != (4, 4) or not np.isfinite(pose).all()
                or not np.allclose(pose[2:], np.eye(4)[2:])
                or not np.allclose(pose[:3, :3].T @ pose[:3, :3], np.eye(3))
                or np.linalg.det(pose[:3, :3]) < 0):
            raise ValueError('Expected a levelled planar seed')
        return _test(self.banks[target_id], self.banks[source_id], pose)

    def assess(self, target_id, source_id, T_target_source):
        return self.assess_both(target_id, source_id, T_target_source)[0]

    def strict_assess(self, target_id, source_id, T_target_source):
        return self.assess_both(target_id, source_id, T_target_source)[1]

"""E2: choose an extra verification, never estimate or accept an alignment.

The caller reserves a separate discovery slot, supplies a ranked, unchecked
single-peer shortlist, and runs an independent unseeded verifier on our pick.
This replay ablation reads both cameras' stored images. It is not a cheap
remote descriptor, and cannot be treated as free on a constrained link.
"""
import math
from itertools import islice

import numpy as np

from collab_geometry import _backproject_pixels, transform, valid_transform
from collab_witness_search import _metadata


MAX_TARGETS = 24
MAX_HISTORY = 32


def _camera(frame):
    # The replay harness may use integer IDs, unlike the live backend. The
    # witness metadata validator only uses the ID to test its presence.
    if not isinstance(frame, dict) or frame.get('id') is None:
        return None
    return _metadata(dict(frame, id=str(frame['id'])))


def _session(frame):
    return frame['robot_id'], frame['source_id'], frame['feature_space_id']


def _recent(query, peer, history):
    poses = []
    for source, target, relation in reversed(history[-MAX_HISTORY:]):
        if _session(source) != _session(query) or _session(target) != _session(peer):
            continue
        try:
            poses.append((valid_transform(source['T_local_camera']),
                          valid_transform(target['T_local_camera']), valid_transform(relation)))
        except (KeyError, TypeError, ValueError):
            continue
    return poses


def _near(left, right, metres, degrees):
    """Pairwise pose agreement, including rotation around the optical axis."""
    distance = np.linalg.norm(left[:, None, :3, 3] - right[None, :, :3, 3], axis=2)
    trace = np.einsum('ijk,ljk->il', left[:, :3, :3], right[:, :3, :3])
    return (distance <= metres) & (trace >= 1 + 2 * math.cos(math.radians(degrees)))


def _rivals(query_pose, poses):
    sources, targets, relations = (np.stack(col) for col in zip(*poses))
    # Compare predictions at the query camera, not translations at an
    # arbitrary local origin. Ties prefer the most recent measured transform.
    predicted = relations @ query_pose
    compatible = _near(predicted, predicted, .18, 7.)
    repeated = _near(sources, sources, .12, 6.) & _near(targets, targets, .12, 6.)
    independent = []
    for i in range(len(poses)):
        if not (repeated[i, independent] & compatible[i, independent]).any():
            independent.append(i)
    votes = compatible[:, independent].sum(axis=1)
    best = int(votes.argmax())
    alternatives = np.flatnonzero(~compatible[best])
    if not len(alternatives):
        return None
    runner_up = alternatives[votes[alternatives].argmax()]
    return predicted[[best, runner_up]]


def _samples(meta):
    _, K, depth, rgb = meta
    h, w = depth.shape
    # Deterministic cell centres, at most 192 rays even on a large image.
    y = (np.arange(min(h, 12)) + .5) * h / min(h, 12)
    x = (np.arange(min(w, 16)) + .5) * w / min(w, 16)
    pixels = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2).astype(int)
    points, valid = _backproject_pixels(pixels, depth, K)
    u, v = pixels[valid].T
    cells = (4 * u // w) + 4 * (3 * v // h)
    return points[valid], rgb[v, u].astype(np.int16), cells


def _project(samples, pose, meta):
    """Two *positive* observations: matching surface, or measured free space."""
    _, K, depth, rgb = meta
    points, colors, _ = samples
    projected = transform(points, pose)
    forward = (projected[:, 2] > .15) & (projected[:, 2] < 8.)
    pixels = projected[forward] @ K.T
    uv = pixels[:, :2] / pixels[:, 2:]
    observed, valid = _backproject_pixels(uv, depth, K)
    indices = np.flatnonzero(forward)[valid]
    gap = observed[valid, 2] - projected[indices, 2]
    u, v = np.rint(uv[valid]).astype(int).T
    similar = np.abs(rgb[v, u] - colors[indices]).mean(axis=1) < 40.
    agrees = np.zeros(len(points), bool)
    free = np.zeros(len(points), bool)
    agrees[indices] = (np.abs(gap) < .15) & similar
    # A missing pixel, different colour or a nearer occluder is not a veto.
    free[indices] = gap > .18
    return agrees, free


def _evidence(samples, poses, meta):
    # Compare the *same* rays across the two hypotheses. Different amounts
    # of visible surface alone do not distinguish them.
    points, _, cells = samples
    support = np.zeros(2)
    conflict = np.zeros(2)
    if len(points) < 24:
        return support, conflict
    results = [_project(samples, pose, meta) for pose in poses]
    for i, (agree, _) in enumerate(results):
        support[i] = agree.sum() / 192.
        contrast = agree & results[1-i][1]
        # A small isolated depth change (e.g. a moved pot) is not sufficient.
        if contrast.sum() >= 8 and len(np.unique(cells[contrast])) >= 3:
            conflict[i] = contrast.sum() / 192.
    return support, conflict


def _disagreement(source, target, query, predictions):
    poses = np.linalg.inv(target[0]) @ predictions
    forward, f_diff = _evidence(source, poses, target)
    if forward.max() < .08:
        return 0.
    reverse, r_diff = _evidence(_samples(target), np.linalg.inv(poses), query)
    # Require observable overlap in both directions under the same explanation.
    # Free-space violations can be one-sided (the reverse can be occluded).
    support = np.minimum(forward, reverse)
    return float(np.max(np.where(support >= .08, support * (f_diff + r_diff), 0.)))


def select_pair(query, candidates, history, mode):
    """Return a target ID or None. Score ties retain input order.

    candidates: (target frame, score) in descending retrieval order.
    history: chronological (query-side frame, peer frame, T_peerLocal_queryLocal)
    triples of previously verified measurements. No solver poses or labels.
    Without two rivals, discrimination uses the diversity baseline. With
    indistinguishable rivals it abstains, leaving the discovery slot intact.
    """
    if mode not in ('score', 'diverse', 'discriminate'):
        raise ValueError('unknown selection mode')
    q = _camera(query)
    if q is None:
        return None
    bank = []
    for target, score in islice(candidates, MAX_TARGETS):
        t = _camera(target)
        if (t is None or target['robot_id'] == query['robot_id']
                or target['source_id'] == query['source_id']
                or target['feature_space_id'] != query['feature_space_id']
                or not math.isfinite(score)):
            continue
        if bank and _session(target) != _session(bank[0][0]):
            return None
        bank.append((target, t))
    if not bank:
        return None
    first = bank[0][0]
    if mode == 'score':
        return first['id']
    poses = _recent(query, first, history)
    if not poses:
        return first['id']
    prior = np.stack([t for _, t, _ in poses])
    unseen = ~_near(np.stack([t[0] for _, t in bank]), prior, .12, 6.).any(axis=1)
    rivals = _rivals(q[0], poses) if mode == 'discriminate' else None
    if rivals is None:
        return bank[int(unseen.argmax())][0]['id']
    samples = _samples(q)
    best, choice = 0., None
    for i, (target, t) in enumerate(bank):
        gain = _disagreement(samples, t, q, rivals) * (1. if unseen[i] else .5)
        if gain > best:
            best, choice = gain, target['id']
    return choice

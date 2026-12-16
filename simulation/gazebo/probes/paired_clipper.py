"""Geometric baselines for E16, using the official MIT CLIPPER solver.

The `clipper` and `gravity` modes follow MIT ROMAN v0.1.3's
SubmapAlignParams, ROMANRegistration and submap_align. Neither is full
ROMAN: both see only the supplied 3D centroids. Use the MIT-ACL/clipper
revision below; it includes the upstream fe3e802 fix for featureless modes.
"""
import numpy as np
from scipy.spatial.transform import Rotation


CLIPPER_REVISION = '0666d38db21c9e30ea666de6d503efe32a017daa'
METHODS = ('clipper', 'gravity')


def _centres(x):
    p = np.asarray(x, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('Expected finite N x 3 centroids in metres')
    return p


def _fit(target, source):
    """3D Arun fit, reject inverted maps, then keep yaw and original XYZ."""
    dst = target.mean(axis=0)
    src = source.mean(axis=0)
    u, _, vt = np.linalg.svd((target - dst).T @ (source - src))
    if np.linalg.det(u @ vt) < 0:
        vt[-1] *= -1
    r = u @ vt
    yaw, pitch, roll = Rotation.from_matrix(r).as_euler('ZYX')
    if max(abs(pitch), abs(roll)) > np.pi / 2:
        return None
    pose = np.eye(4)
    pose[:3, 3] = dst - r @ src
    pose[:3, :3] = Rotation.from_euler('z', yaw).as_matrix()
    return pose


def solve(target_centres, source_centres, method='clipper', seed=2026):
    """Return target-from-source and (target, source) index pairs, or None and no pairs.

    Both inputs must already be in gravity-aligned, Z-up submap coordinates.
    No confidence/acceptance policy or reference pose enters the solver.
    """
    if method not in METHODS:
        raise ValueError(f'Unsupported method: {method}')
    target, source = map(_centres, (target_centres, source_centres))
    empty = (None, np.empty((0, 2), dtype=np.int64))
    if min(len(target), len(source)) < 3:
        return empty

    import clipperpy
    params = clipperpy.invariants.ROMANParams()
    params.point_dim = 3
    params.ratio_feature_dim = params.cos_feature_dim = 0
    params.sigma = 0.4
    params.epsilon = 0.6
    params.mindist = 0.2
    params.gravity_guided = method == 'gravity'
    params.gravity_unc_ang_rad = 0.0
    params.drift_aware = False
    invariant = clipperpy.invariants.ROMAN(params)
    registration = clipperpy.CLIPPERPairwiseAndSingle(invariant, clipperpy.Params())
    all_pairs = clipperpy.utils.create_all_to_all(len(target), len(source))
    registration.score_pairwise_and_single_consistency(target.T, source.T, all_pairs)
    # One explicit draw from the same uniform distribution as CLIPPER's
    # unseeded randvec. No best-of-N or per-case seed selection.
    registration.solve(np.random.default_rng(seed).random(len(all_pairs)))
    pairs = registration.get_selected_associations().astype(np.int64)
    if len(pairs) < 3:
        return empty
    pose = _fit(target[pairs[:, 0]], source[pairs[:, 1]])
    return empty if pose is None else (pose, pairs)

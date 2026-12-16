"""E17: MIT ROMAN registration on a shared, externally supplied object bank.

Use the native clipperpy ROMAN invariant and solver from the v0.1.3 submodule.
This tests registration, not ROMAN's segmentation, tracking, VIO or full SLAM.
See mit-acl/roman at 767c4016: roman/object/segment.py, align/roman_registration.py,
params/submap_align_params.py and align/submap_align.py.
"""
from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.spatial import ConvexHull, QhullError

from paired_clipper import _fit


ROMAN_REVISION = '767c4016043221714af55d1b1cd940d6ae3082fd'
CLIPPER_REVISION = '77d5e6835cd76f4053953bdb95b1cc469ad94d42'
# The paper (Table I) and the tagged release disagree on the saturation point.
# All other registration settings are identical. Never choose by evaluation score.
COSINE_MAX = {'roman': 0.95, 'roman_release': 1.0}
METHODS = tuple(COSINE_MAX)


@dataclass(frozen=True)
class Prepared:
    features: np.ndarray  # [centre xyz, linearity, planarity, scattering, volume, embedding...]
    indices: np.ndarray   # original indices before rejecting missing shape evidence
    reasons: dict

    @property
    def discarded(self):
        return sum(self.reasons.values())


def _shape(points):
    p = np.asarray(points, dtype=np.float64)
    if p.size == 0:
        return None, 'too_few_points'
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError('Expected finite N x 3 points')
    if len(p) < 5:
        return None, 'too_few_points'
    q = p - p.mean(axis=0)
    values = np.linalg.svd(q.T @ q, compute_uv=False)
    if values[2] <= 3 * np.finfo(float).eps * values[0]:
        return None, 'rank_deficient'
    # Open3D's legacy OrientedBoundingBox.create_from_points uses PCA of
    # the convex hull vertices, not of the entire cloud. Axis order and
    # eigenvector signs have no effect on the product of extents.
    try:
        h = q[ConvexHull(q).vertices]
    except QhullError:
        return None, 'degenerate_hull'
    h = h - h.mean(axis=0)
    _, axes = np.linalg.eigh(h.T @ h)
    volume = np.prod(np.ptp(h @ axes, axis=0))
    a, b, c = values
    attrs = np.array([(a-b)/a, (b-c)/a, c/a, volume])
    if not np.isfinite(attrs).all() or np.any(attrs <= 0):
        # A zero ratio on both sides would give the native solver 0/0.
        return None, 'degenerate_ratios'
    return attrs, None


def shape(points):
    """ROMAN linearity, planarity, scattering and oriented volume, or None."""
    return _shape(points)[0]


def prepare(objects):
    """Prepare once per submap. 'shape' optionally supplies the four wire values."""
    if isinstance(objects, Prepared):
        return objects
    rows, indices, rejected = [], [], Counter()
    dim = None
    for i, obj in enumerate(objects):
        centre = np.asarray(obj['centre'], dtype=np.float64)
        if centre.shape != (3,) or not np.isfinite(centre).all():
            raise ValueError('Expected finite 3D centre')
        if 'shape' in obj:
            attrs = obj['shape']
            if attrs is None:
                rejected['missing_shape'] += 1
                continue
            attrs = np.asarray(attrs, dtype=np.float64)
            if attrs.shape != (4,) or not np.isfinite(attrs).all() or np.any(attrs <= 0):
                raise ValueError('Expected four positive finite ROMAN shape values')
        else:
            attrs, reason = _shape(obj['points'])
            if attrs is None:
                rejected[reason] += 1
                continue
        vector = np.asarray(obj['embedding'], dtype=np.float64)
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            raise ValueError('Expected a finite semantic vector')
        norm = np.linalg.norm(vector)
        if not norm or not np.isfinite(norm):
            raise ValueError('Cannot normalize semantic vector')
        if dim is not None and dim != len(vector):
            raise ValueError('Inconsistent embedding dimensions')
        dim = len(vector)
        indices.append(i)
        rows.append(np.concatenate([centre, attrs, vector/norm]))
    matrix = np.stack(rows) if rows else np.empty((0, 7))
    return Prepared(matrix, np.asarray(indices, dtype=np.int64), dict(rejected))


def _native(dim, method):
    import clipperpy

    p = clipperpy.invariants.ROMANParams()
    p.point_dim = 3
    p.ratio_feature_dim = 4
    p.cos_feature_dim = dim
    p.sigma, p.epsilon, p.mindist = 0.4, 0.6, 0.2
    p.ratio_epsilon = np.zeros(4)
    p.distance_weight = p.ratio_weight = p.cosine_weight = 1.0
    p.cosine_min, p.cosine_max = 0.85, COSINE_MAX[method]
    p.fusion_method = clipperpy.invariants.ROMAN.GEOMETRIC_MEAN
    p.gravity_guided = True
    p.drift_aware = False
    invariant = clipperpy.invariants.ROMAN(p)
    return clipperpy.CLIPPERPairwiseAndSingle(invariant, clipperpy.Params())


def solve(target, source, method='roman', seed=2026):
    """Return target-from-source and original index pairs, or None and no pairs.

    Inputs are gravity-aligned, Z-up submaps in metres, either raw object lists
    or prepare() results. The solver gets no timestamps or reference poses.
    """
    if method not in METHODS:
        raise ValueError(f'Unsupported method: {method}')
    target, source = prepare(target), prepare(source)
    a, b = target.features, source.features
    no_pose = (None, np.empty((0, 2), dtype=np.int64))
    if min(len(a), len(b)) < 3:
        return no_pose
    if a.shape[1] != b.shape[1]:
        raise ValueError('Inconsistent embedding dimensions across submaps')

    import clipperpy
    registration = _native(a.shape[1]-7, method)
    assignments = clipperpy.utils.create_all_to_all(len(a), len(b))
    registration.score_pairwise_and_single_consistency(a.T, b.T, assignments)
    # One deterministic draw instead of upstream's random-device uniform draw.
    registration.solve(np.random.default_rng(seed).random(len(assignments)))
    pairs = registration.get_selected_associations()
    if len(pairs) < 3:
        return no_pose
    i, j = pairs.T
    transform = _fit(a[i, :3], b[j, :3])
    if transform is None:
        return no_pose
    return transform, np.column_stack((target.indices[i], source.indices[j]))

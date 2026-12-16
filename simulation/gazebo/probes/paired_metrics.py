"""Scoring only: never use these reference poses to generate predictions.

ROMAN comparison conventions from mit-acl/roman a05975e01b954d5a619e179d7df6416ca7a502c6,
roman/align/{evaluate,submap_align}.py. The paper's pose test is not its place
recognition test. In particular only the former filters by camera intersection.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def gravity(T):
    """Keep the original FLU translation and ZYX yaw, remove pitch and roll."""
    out = np.array(T, dtype=float, copy=True)
    yaw = Rotation.from_matrix(out[:3, :3]).as_euler('ZYX')[0]
    out[:3, :3] = Rotation.from_euler('z', yaw).as_matrix()
    return out


def _triangle(K):
    # Image edges u=0,640 and optical z=0,20 m. At height h/2, in the
    # gravity-aligned forward-left plane, the vertical ray coordinate vanishes.
    fx, cx = K[0, 0], K[0, 2]
    if not np.isfinite([fx, cx]).all() or fx <= 0:
        raise ValueError('Invalid camera intrinsics')
    return np.array([[0., 0.], [20., 20.*cx/fx], [20., 20.*(cx-640)/fx]])


def eligible(T_target_source, K_target, K_source):
    """Test 3D centre distance and intersection of closed, top-down FoV triangles.

    T_target_source = inv(gravity(target)) @ gravity(source) using GT FLU.
    No depth, image content, visibility prior or per-method threshold.
    """
    if not np.linalg.norm(T_target_source[:3, 3]) <= 10.:
        return False
    a = _triangle(K_target)
    b = _triangle(K_source) @ T_target_source[:2, :2].T + T_target_source[:2, 3]
    # Separating-axis test for two convex polygons. Boundary contact counts,
    # as for the original Shapely Polygon.intersects test.
    edges = np.vstack([np.roll(p, 1, axis=0) - p for p in (a, b)])
    normals = edges[:, ::-1] * [1., -1.]
    x, y = a @ normals.T, b @ normals.T
    return bool(np.all((x.max(0) >= y.min(0)) & (y.max(0) >= x.min(0))))


def grade(T_target_source, pred_or_None):
    """Preserve every eligible row, including abstentions and failed solves."""
    T = T_target_source
    row = dict(distance=float(np.linalg.norm(T[:3, 3])),
               yaw=float(abs(np.degrees(np.arctan2(T[1, 0], T[0, 0])))),
               m=None, deg=None, ok=False)
    if pred_or_None is not None and np.isfinite(pred_or_None).all():
        delta = np.linalg.inv(pred_or_None) @ T
        m = float(np.linalg.norm(delta[:3, 3]))
        deg = float(np.degrees(Rotation.from_matrix(delta[:3, :3]).magnitude()))
        row.update(m=m, deg=deg, ok=m <= 1. and deg <= 5.)
    return row


def heading_bins(rows):
    """Input is the eligible set, *including* unreturned estimates.

    As in the public evaluator both sides of each interval are inclusive.
    Table II averages the three rates, not all the pairs. Do not silently
    compare a one- or two-bin result to the published three-bin mean.
    """
    rows = list(rows)
    result = {}
    for label, lo, hi in [('same', 0., 60.), ('cross', 60., 120.),
                          ('opposite', 120., 180.), ('all', 0., 180.)]:
        group = [r for r in rows if lo <= r['yaw'] <= hi]
        passed = sum(bool(r['ok']) for r in group)
        result[label] = dict(passed=passed, total=len(group),
                             rate=passed / len(group) if group else None)
    rates = [result[key]['rate'] for key in ('same', 'cross', 'opposite')]
    result['macro'] = None if None in rates else sum(rates)/3
    return result


def _auc(points):
    """Integrate in sweep order, extending last precision to zero recall."""
    if not points:
        return None
    total = 0.
    prev_r, prev_p = 0., points[-1][1]
    for r, p in reversed(points):
        total += (r-prev_r) * (prev_p+p) / 2
        prev_r, prev_p = r, p
    return total


def place_auc(distances, counts):
    """ROMAN default place-recognition PR sweep, plus tie diagnostics.

    Use full symmetric matrices in original run/time order. NaN distances
    denote same-run cells ONLY: keep all finite distant cross-run alternatives
    (even >=30 m). Counts are object association counts, zero on failure.
    No pose success requirement. As in the released evaluator, the first
    maximum wins, even for an all-zero row at threshold 0. The separate
    positive-only AUC shows sensitivity to those forced guesses.
    """
    d, c = np.asarray(distances, dtype=float), np.asarray(counts, dtype=float)
    if d.shape != c.shape or d.ndim != 2 or d.shape[0] != d.shape[1]:
        raise ValueError('Expected paired square matrices')
    cross = ~np.isnan(d)
    if (np.any(np.diag(cross)) or np.any(d[cross] < 0) or not np.isfinite(d[cross]).all()
            or not np.allclose(d, d.T, equal_nan=True)
            or not np.isfinite(c[cross]).all() or (c[cross] < 0).any()
            or not np.array_equal(c[cross], c.T[cross])):
        raise ValueError('Expected symmetric cross-run distances and counts')
    # Drop both queries AND candidates without a strictly <10 m peer.
    idx = np.flatnonzero((d < 10.).any(axis=1))
    out = dict(queries=len(idx), excluded=len(d)-len(idx), auc=None,
               positive_only_auc=None, ties=0, mixed_ties=0, zero_top=0, sweep=[])
    if not len(idx):
        return out
    matches = np.ix_(idx, idx)
    overlap = d[matches] < 30.
    scores = np.where(cross[matches], c[matches], -np.inf)
    top = scores.argmax(axis=1)
    best = scores[np.arange(len(idx)), top]
    hit = overlap[np.arange(len(idx)), top]
    tied = scores == best[:, None]
    out.update(ties=int((tied.sum(axis=1) > 1).sum()),
               mixed_ties=int(((tied & overlap).any(axis=1) & (tied & ~overlap).any(axis=1)).sum()),
               zero_top=int((best == 0).sum()))
    points = []
    for k in range(21):
        accepted = int((best >= k).sum())
        correct = int(((best >= k) & hit).sum())
        precision = correct / accepted if accepted else None
        recall = correct / len(idx)
        out['sweep'].append(dict(min_assoc=k, accepted=accepted, correct=correct,
                                 precision=precision, recall=recall))
        if precision is not None:
            points.append((recall, precision))
    out['auc'] = _auc(points)
    out['positive_only_auc'] = _auc(points[1:])
    return out

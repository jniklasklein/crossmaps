"""E34: change only the assignment of the already eligible compact parts.

N is the sealed E33 control. HG solves the maximum-weight partial bipartite
assignment. GC searches a joint affinity + distance-consistency objective;
its bounded iterations are a heuristic, not a certificate of optimality.
No reference poses, instance labels, new features or new requests.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

import collab_cached_layout30 as layout
import collab_correspondence31 as prior
import collab_independent33 as greedy
from collab_landmarks30 import _squared


query = greedy.query
describe = greedy.describe
METHODS = ('N', 'HG', 'GC')


def _agreement(a, b, i, j, selected):
    """E31 spread and distance agreement; siblings cannot reinforce."""
    u, v = i[selected], j[selected]
    da = a.distances[i[:, None], u]
    db = b.distances[j[:, None], v]
    spread = np.clip((np.minimum(da, db) - .15) / .55, 0., 1.)
    support = spread / (1 + ((da - db) / .12)**2)
    same = ((a.owners[i, None] == a.owners[u]) |
            (b.owners[j, None] == b.owners[v]))
    support[same] = 0.
    return support


def _solve(i, j, affinity, a, b, graph):
    """Indices in an affinity-sorted list of *admissible compact* edges."""
    if len(i) < 2:
        return np.arange(len(i))
    _, rows = np.unique(i, return_inverse=True)
    _, cols = np.unique(j, return_inverse=True)
    shape = (int(rows.max()) + 1, int(cols.max()) + 1)
    if min(shape) == len(i):
        return np.arange(len(i))  # No competing endpoints.
    # All admissible affinities are positive. Zero padding implicit in the
    # rectangle lets either side abstain: never emit a filler assignment.
    lookup = np.full(shape, -1, dtype=int)
    lookup[rows, cols] = np.arange(len(i))
    matrix = np.zeros(shape)

    def linear(weights):
        matrix[rows, cols] = weights
        chosen = lookup[linear_sum_assignment(matrix, maximize=True)]
        return np.sort(chosen[chosen >= 0])

    best = linear(affinity)
    if not graph or min(shape) == 1:
        return best

    # For selected x, maximize s.x + x'Qx. Q_pq is geometric mean
    # affinity times agreement / (maximum possible cardinality - 1).
    # Thus 0 <= relational bonus <= total affinity. No cardinality reward
    # from a second part of the same parent reinforcing its sibling.
    # Materialize only columns in use, not the full edge x edge matrix.
    def product(selection):
        agreement = _agreement(a, b, i, j, selection)
        weights = np.sqrt(affinity[:, None] * affinity[selection])
        return (weights * agreement).sum(axis=1) / (min(shape) - 1)

    # Explore linearizations from both controls. Score the actual quadratic
    # objective, not its tangent, even when a step cycles or goes downhill.
    seed, used_i, used_j = [], set(), set()
    for k, (u, v) in enumerate(zip(i, j)):
        if u not in used_i and v not in used_j:
            seed.append(k)
            used_i.add(u)
            used_j.add(v)
    seen, highest = set(), -np.inf
    for selection in (best, np.asarray(seed)):
        for step in range(6):  # evaluate each seed and up to five updates
            key = tuple(selection)
            if key in seen:
                break
            seen.add(key)
            qx = product(selection)
            objective = (affinity[selection] + qx[selection]).sum()
            if objective > highest:
                best, highest = selection, objective
            if step < 5:
                selection = linear(affinity + 2 * qx)
    return best


def _select(a, b, i, j, affinity, method):
    order = np.argsort(-affinity, kind='stable')
    order = order[affinity[order] >= .09]
    compact = order[a.scale[i[order]] == 1.]
    selected = compact[_solve(i[compact], j[compact], affinity[compact], a, b,
                              method == 'GC')]
    # E33 noncompact fallback: mutual best including occupied competitors.
    taken = set(j[selected])
    best_i, best_j = {}, {}
    for p in order:
        best_i.setdefault(i[p], p)
        best_j.setdefault(j[p], p)
    extra = [p for u, p in best_i.items() if a.scale[u] < 1 and
             j[p] not in taken and best_j[j[p]] == p]
    return np.concatenate((selected, np.asarray(extra, dtype=int)))

def correspond(a, b, T, method):
    if method not in METHODS:
        raise ValueError('Unknown assignment method: ' + str(method))
    if method == 'N':
        return greedy.correspond(a, b, T)
    empty = prior.Report((), np.zeros((0, 0)), 0.)
    if a is None or b is None:
        return empty
    # E31 gates and measurements with E33's owner-neutral quality. These
    # sealed modules expose only accepted pairs, not competing hypotheses.
    T = np.asarray(T)
    R, t = T[:3, :3].T, T[:3, 3]
    gap = _squared((a.centers @ R + t)[:, None] - b.centers)
    radius = np.minimum(.55, a.radius[:, None] + b.radius)
    i, j = np.nonzero(gap < (.10 + .6 * radius)**2)
    if not len(i):
        return empty
    x, y = a.points[i] @ R + t, b.points[j]
    d2 = _squared(x)[:, :, None] + _squared(y)[:, None, :] - 2 * (x @ y.transpose(0, 2, 1))
    scale = .055 + .15 * radius[i, j]
    sx = np.maximum(0., 1 - d2.min(2) / (2 * scale[:, None]**2)).mean(1)
    sy = np.maximum(0., 1 - d2.min(1) / (2 * scale[:, None]**2)).mean(1)
    coverage = np.sqrt(sx * sy)
    appearance = 1 / (1 + _squared((a.color[i] - b.color[j]) / [.30, .30, .70]))
    affinity = coverage * appearance * np.sqrt(a.weight[i] * b.weight[j])

    kept = _select(a, b, i, j, affinity, method)
    if not len(kept):
        return empty
    i, j = i[kept], j[kept]
    # The assignment objective is NOT the vote. Recompute the same E33
    # budget and score on the chosen rows, without a second graph bonus.
    strength = affinity[kept] * a.scale[i]
    strength *= np.sqrt(a.reliability[i] * b.reliability[j])
    left, shared_a = prior._budget(a.owners[i], strength)
    right, shared_b = prior._budget(b.owners[j], strength)
    votes = strength * np.minimum(left, right)
    pairs = tuple(prior.Pair(int(i[k]), int(j[k]), float(coverage[p]), float(appearance[p]),
                             float(affinity[p]), float(votes[k]), bool(shared_a[k] or shared_b[k]),
                             bool(a.scale[i[k]] < 1), bool(a.scale[i[k]] == 1))
                  for k, p in enumerate(kept))
    agreement = _agreement(a, b, i, j, np.arange(len(i)))
    evidence = .45 * votes.max() + np.sqrt(votes @ agreement @ votes)
    return prior.Report(pairs, agreement, float(1 - np.exp(-evidence / 2.5)))


def rerank(query, choices, placement, method):
    if placement is None or len(choices) < 2:
        return choices[0][0]
    predicted = placement @ query.pose

    def score(row):
        _, cosine, target = row
        T = np.linalg.inv(target.pose) @ predicted
        overlap = .5 * (layout._coverage(query, target, T)
                        + layout._coverage(target, query, np.linalg.inv(T)))
        base = cosine + .22 * overlap + .05 * max(0., T[2, 2])
        return base + .22 * correspond(query.objects, target.objects, T, method).score

    return max(choices, key=score)[0]

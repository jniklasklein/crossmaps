"""E29: rank requests using local and delivered object memories, never certify a pose.

The graph is implicit in a metric neighbourhood at the *current* revision:
its edges need not have both endpoints in any one image.  Placements are
T_peerLocal_ownLocal. No gravity assumption or signed camera-range ordering.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hypothesis:
    T: np.ndarray
    support: int
    score: float


def _quality(nodes):
    # A singleton can still be a useful landmark. Repetition saturates;
    # uncertainty both discounts a vote and widens its spatial gate.
    return np.array([n.quality * (.55 + .45*n.stability) *
                     (.8 + .2*min(n.count, 3)/3) / (1 + n.sigma/.35) for n in nodes])


def _cosines(left, right):
    """One vote per track. Best cross-view DINO cosine over its prototypes."""
    def bank(nodes):
        blocks = [n.features for n in nodes]
        return np.concatenate(blocks), np.cumsum([0]+[len(x) for x in blocks[:-1]])
    x, i = bank(left)
    y, j = bank(right)
    if x.shape[1] != y.shape[1]:
        raise ValueError('Incompatible object descriptor dimensions')
    return np.maximum.reduceat(np.maximum.reduceat(x @ y.T, i, axis=0), j, axis=1)


def _distance(x):
    return np.linalg.norm(x[:, None] - x[None], axis=-1)


def _fit(x, y, weights):
    """Batched proper rigid fits. Return a mask of non-collinear fits."""
    w = weights / np.maximum(weights.sum(axis=1, keepdims=True), 1e-12)
    a, b = w @ x, w @ y
    u, s, vt = np.linalg.svd(((x-a[:, None])*w[:, :, None]).transpose(0, 2, 1)
                             @ (y-b[:, None]))
    v = vt.transpose(0, 2, 1).copy()
    v[:, :, 2] *= np.where(np.linalg.det(u @ vt) < 0, -1., 1.)[:, None]
    T = np.tile(np.eye(4), (len(w), 1, 1))
    T[:, :3, :3] = v @ u.transpose(0, 2, 1)
    T[:, :3, 3] = b - np.einsum('ijk,ik->ij', T[:, :3, :3], a)
    return T, s[:, 1] > .0036  # weighted second spatial axis above ~6 cm


def _same(a, b, point):
    # Test offsets at the query, not an arbitrary odometry origin.
    return (np.linalg.norm((a-b)[:3] @ point) <= .35 and
            np.sum(a[:3, :3] * b[:3, :3]) >= 1 + 2*np.cos(np.deg2rad(12)))


def _neighbourhood(own, view):
    # Keep query anchors and landmarks from earlier, possibly disjoint views.
    names = list(own.nodes)
    anchors = set(view.tracks)
    focus = [own.nodes[k].xyz for k in anchors if k in own.nodes]
    if not focus:
        return [], []
    nodes = list(own.nodes.values())
    xyz = np.array([node.xyz for node in nodes])
    dist = np.min(np.linalg.norm(xyz[:, None]-focus, axis=-1), axis=1)
    visible = np.array([k in anchors for k in names])
    order = np.argsort(-(_quality(nodes)/(1+dist) + visible), kind='stable')
    ids = order[dist[order] <= 3.][:24]
    return [nodes[i] for i in ids], visible[ids]


def hypotheses(own, peer, qid):
    """Up to three SE(3) modes from uncertainty-weighted triangle consensus."""
    if getattr(own, 'space', None) != getattr(peer, 'space', None):
        return []
    view = own.views[qid]
    left, query = _neighbourhood(own, view)
    right = list(peer.nodes.values())
    if min(len(left), len(right)) < 3:
        return []
    sim = _cosines(left, right)
    # Discount tracks that look equally plausible at many different locations.
    repeat = (sim >= np.maximum(.60, sim.max(1, keepdims=True)-.045)).sum(1)
    i = np.repeat(np.arange(len(left)), 3)
    j = np.argsort(-sim, axis=1, kind='stable')[:, :3].ravel()
    ok = sim[i, j] >= .55
    i, j = i[ok], j[ok]
    if len(i) < 3:
        return []
    w = ((sim[i, j]-.50) * np.sqrt(_quality(left)[i]*_quality(right)[j]) *
         np.where(query[i], 1., .8) / np.maximum(repeat[i], 1)**.35)
    x = np.array([a.xyz for a in left])[i]
    y = np.array([a.xyz for a in right])[j]
    sigma = np.hypot([left[a].sigma for a in i], [right[b].sigma for b in j])
    gate = np.clip(.10 + 1.5*sigma, .16, .40)
    dx, dy = _distance(x), _distance(y)
    separated = (dx >= .20) & (dy >= .20)
    # One-to-one, distinct neighbours on both sides; no signed depth order.
    graph = separated & (np.abs(dx-dy) <= np.hypot(gate[:, None], gate))
    # Enumerate triangle closures on the upper triangle only.
    edges = np.triu(graph, 1)
    a, b = np.nonzero(edges)
    rows, c = np.nonzero(edges[a] & edges[b])
    if not len(c):
        return []
    triples = np.column_stack((a[rows], b[rows], c))
    triples = triples[query[i[triples]].any(1)]
    if not len(triples):
        return []
    # Seed with high-scoring triangles, then compare on *all* landmarks.
    merit = w[triples].sum(1)
    triples = triples[np.argsort(-merit, kind='stable')[:64]]
    seeds = np.zeros((len(triples), len(i)))
    np.put_along_axis(seeds, triples, w[triples], axis=1)
    poses, valid = _fit(x, y, seeds)

    def consensus(T):
        pred = x @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
        err = np.linalg.norm(pred-y, axis=-1) / gate
        votes = w * (err < 1.) / (1+err**2)
        # Greedy nonmaximum suppression in both maps. At most 24 selected
        # correspondences per pose, independent of how many masks were sent.
        selected = np.zeros_like(votes)
        for _ in range(len(left)):
            best = votes.argmax(1)
            idx = np.arange(len(T))
            if not np.any(votes[idx, best]):
                break
            # Exhausted rows return column zero from argmax. Do not let a
            # longer consensus in another row erase an earlier vote there.
            active = votes[idx, best] > 0
            selected[idx[active], best[active]] = votes[idx[active], best[active]]
            votes *= separated[best]
        return selected

    inliers = consensus(poses)
    poses, stable = _fit(x, y, inliers)
    inliers = consensus(poses)
    scores = inliers.sum(axis=1)
    support = (inliers > 0).sum(axis=1)
    good = valid & stable & (support >= 3) & (inliers[:, query[i]] > 0).any(1)
    point = view.pose[:, 3]
    modes = []
    for k in np.argsort(-scores, kind='stable'):
        # A tiny accidental triangle must not drive a contrast request when
        # the dominant explanation fits a much larger neighbourhood.
        if modes and scores[k] < .5*modes[0].score:
            break
        if not good[k] or any(_same(poses[k], h.T, point) for h in modes):
            continue
        modes.append(Hypothesis(poses[k], int(support[k]), float(scores[k])))
        if len(modes) == 3:
            break
    return modes


def _visible(points, cameras):
    """Predicted positions in advertised camera frusta; occlusion is unknown."""
    T = np.array([v.pose for v in cameras])
    K = np.array([v.K for v in cameras])
    size = np.array([[v.width, v.height] for v in cameras])
    local = (points[:, None] - T[None, :, None, :3, 3]) @ T[:, :3, :3]
    pixels = local @ K.transpose(0, 2, 1)
    uv = pixels[..., :2] / np.maximum(pixels[..., 2:], .01)
    return ((local[..., 2] > .1) & np.all(uv >= 0, axis=-1) &
            np.all(uv < size[:, None], axis=-1))


def rank(own, peer, qid, poses, *, active, cached, exclude, first_pose=None):
    """Rank untried frames. No access to their pixels, fits, or future data.

    Active utility is a heuristic, not calibrated entropy: prefer views of
    landmarks for which competing placements predict different appearance,
    conditional on different predicted neighbours. Never interpret a missing
    landmark as evidence against a place.
    """
    if not poses or not peer.nodes:
        return []
    view = own.views[qid]
    left = [own.nodes[k] for k in dict.fromkeys(view.tracks) if k in own.nodes]
    keys = [k for k in peer.views if k not in exclude]
    if not left or not keys:
        return []
    cameras = [peer.views[k] for k in keys]
    right = list(peer.nodes.values())
    modes = list(poses)
    if active and first_pose is not None:
        modes = [Hypothesis(first_pose, 0, poses[0].score)] + [
            h for h in modes if not _same(first_pose, h.T, view.pose[:, 3])]
    T = np.array([h.T for h in modes])
    points = np.array([a.xyz for a in left]) @ T[:, :3, :3].transpose(0, 2, 1) + T[:, None, :3, 3]
    dist = np.linalg.norm(points[:, :, None]-[a.xyz for a in right], axis=-1)
    nearest = dist.argmin(2)
    d = dist.min(2)
    sigma = np.hypot([a.sigma for a in left], np.array([a.sigma for a in right])[nearest])
    known = d < np.clip(.15+2*sigma, .25, .6)
    # A split in the query map must not give the same physical neighbour
    # multiple votes. Reserve each peer landmark for its nearest prediction.
    for row in range(len(T)):
        order = np.argsort(np.where(known[row], d[row], np.inf), kind='stable')
        _, keep = np.unique(nearest[row,order], return_index=True)
        used = np.zeros(len(left), dtype=bool)
        used[order[keep]] = True
        known[row] &= used
    appearance = _cosines(left, right)[np.arange(len(left)), nearest]
    # Require the peer to have observed the predicted landmark in this view.
    posted = np.zeros((len(cameras), len(right)), dtype=bool)
    ids = {k:i for i,k in enumerate(peer.nodes)}
    for row, camera in enumerate(cameras):
        posted[row, [ids[k] for k in camera.tracks if k in ids]] = True
    seen = _visible(points, cameras) & posted[:, nearest].transpose(1, 0, 2) & known[:, None]
    weight = _quality(left) * _quality(right)[nearest]
    quality = np.sqrt(weight) * np.clip((appearance-.4)/.6, 0., 1.)
    forward = (T @ view.pose)[:, :3, 2]
    facing = forward @ np.array([v.pose[:3, 2] for v in cameras]).T
    # Prefer cameras likely to yield an independent RGB-D fit, but retain
    # opposite-view proposals. No shared coordinate frame is assumed.
    overlap = (seen * quality[:, None]).sum(2) * (.55+.45*facing)
    confidence = np.array([h.score for h in modes], dtype=float)
    confidence /= max(1e-9, confidence.max())
    utility = overlap * confidence[:, None]
    if active:
        if len(modes) > 1:
            # Positive contrasts only. Confusing repeated arrangements with
            # identical objects should not acquire a novelty bonus.
            valid = known[:, None] & known[None]
            diff = np.abs(appearance[:, None]-appearance[None])
            distinct = nearest[:, None] != nearest[None]
            gain = np.max(valid * distinct * np.minimum(1., 3*diff) *
                          confidence[None, :, None], axis=1)
            utility += (seen * gain[:, None] * quality[:, None]).sum(2) * confidence[:, None]
        # An alternative capture at essentially the same camera pose buys
        # little extra evidence. Use the actual advertised payload on misses
        # and a bounded discount on cache hits, not an infinite reward.
        cam = np.array([v.pose for v in cameras])
        for k in sorted(exclude):
            if k not in peer.views:
                continue
            past = peer.views[k].pose
            nearby = np.linalg.norm(cam[:, :3, 3]-past[:3, 3], axis=1) < .12
            aligned = np.sum(cam[:, :3, :3]*past[:3, :3], axis=(1, 2)) > 1+2*np.cos(np.deg2rad(6))
            utility[:, nearby & aligned] *= .45
        costs = np.array([max(1, v.size) for v in cameras], float)
        typical = np.median(costs)
        costs[[k in cached for k in keys]] = 0.
        utility /= np.clip(costs/typical, .5, 2.)[None]
    scores = utility.max(0)
    return [keys[i] for i in np.argsort(-scores, kind='stable') if scores[i] > 0.]

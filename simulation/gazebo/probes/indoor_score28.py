"""E28 judge only. Call after verifying and sealing the six blind predictions.

Scores are in metres. ATE is the camera-centre translation RMSE after rigid
alignment (no scaling), not an error on the estimated map transformations.
One gauge per agent intentionally hides relative misalignment; the team
score uses one gauge for *all* frames and is withheld if disconnected.
"""
from math import comb

import numpy as np

from collab_evaluation import error, rigid
from scene_score27 import joint, outcome, summary


def _track(poses):
    a = np.asarray(poses, dtype=float)
    if (a.ndim != 3 or a.shape[1:] != (4, 4) or not len(a)
            or not np.isfinite(a).all() or not np.allclose(a[:, 3], [0, 0, 0, 1])
            or not np.allclose(a[:, :3, :3] @ a[:, :3, :3].transpose(0, 2, 1), np.eye(3), atol=1e-5)
            or not np.allclose(np.linalg.det(a[:, :3, :3]), 1., atol=1e-5)):
        raise ValueError('Expected finite camera-to-world SE(3) poses')
    return a


def _propagate(local, anchors):
    """Apply the latest optimized correction, retaining local frame-to-frame motion.

    All optimized anchors are final offline outputs. No interpolation towards
    the next keyframe, no backward filling, no measurements fed into inference.
    """
    dense = np.full_like(local, np.nan, dtype=float)
    end = len(dense)
    for i, pose in sorted(anchors.items(), reverse=True):
        # Set only the interval ending immediately before the next anchor.
        dense[i:end] = (rigid(pose) @ np.linalg.inv(local[i])) @ local[i:end]
        end = i
    return dense


def _rmse(x, y):
    """Least-squares rigid fit of n by 3 point sets with reflection disabled."""
    x = x - x.mean(axis=0)
    y = y - y.mean(axis=0)
    u, _, vt = np.linalg.svd(x.T @ y)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return float(np.sqrt(np.mean(np.sum((x @ u @ vt - y)**2, axis=1))))


def _ate(pred, reference, connected, stride=1):
    pairs, errors, counts = [], {}, {}
    for name in sorted(reference):
        x = pred[name][::stride, :3, 3]
        y = reference[name][::stride, :3, 3]
        n = int(np.isfinite(x).all(axis=1).sum())
        counts[name] = dict(frames=len(y), scored=n)
        errors[name] = _rmse(x, y) if len(y) == n and n >= 3 else None
        pairs.append((x, y))
    complete = None not in errors.values()
    team = _rmse(*(np.concatenate(v) for v in zip(*pairs))) if complete and connected else None
    return dict(frames=sum(c['frames'] for c in counts.values()),
                scored=sum(c['scored'] for c in counts.values()), coverage=counts,
                per_agent_m=errors, mean_agent_m=float(np.mean(list(errors.values()))) if complete else None,
                team_m=team)


def _metrics(pred, reference, connected):
    # MAGiC-SLAM's released Aria configuration maps every fifth frame.
    # This additional sampling control is not a claim about Replica Plus.
    return dict(full=_ate(pred, reference, connected),
                stride5=_ate(pred, reference, connected, stride=5))


def _coverage(agents, times):
    """Earliest reachability through links, separate from direct measurements."""
    groups = {r: {r} for r in agents}
    pairs = 0
    for (a, b), t in sorted(times.items(), key=lambda item: item[1]):
        if a in groups[b]:
            continue
        pairs += len(groups[a])*len(groups[b])
        merged = groups[a] | groups[b]
        for r in merged:
            groups[r] = merged
        if len(merged) == len(agents):
            return pairs, t
    return pairs, None


def _links(pred, frames, grades, agents):
    # Proofs may reuse a measurement in another proof. Count each unordered
    # direct robot pair once for coverage; preserve E27's per-direction
    # first-decision counts and its proof and unique-factor counts separately.
    first, correct, wrong = {}, {}, {}
    for event in pred['proofs']:
        previous, current = [pred['rows'][event[k]][:2] for k in ('earlier', 'now')]
        status = joint(grades[tuple(previous)], grades[tuple(current)])
        query, target = (frames[key] for key in current)
        pair = tuple(sorted((query['robot_id'], target['robot_id'])))
        at = round(float(query['arrival_s']), 6)
        first.setdefault(pair, at)
        if status == 'correct':
            correct.setdefault(pair, at)
        if status == 'wrong':
            wrong.setdefault(pair, at)
    connected_pairs, team = _coverage(agents, first)
    supported_pairs, supported_team = _coverage(agents, correct)
    if connected_pairs != sum(len(g)*(len(g)-1)//2 for g in pred['components']):
        raise ValueError('Proofs and trajectory components disagree')
    return dict(connected_pairs=connected_pairs, connected_team_s=team,
                supported_pairs=supported_pairs, supported_team_s=supported_team,
                wrong_links=len(wrong), first_wrong_s={':'.join(k): v for k, v in wrong.items()})


def score_scene(predictions, frames, local, reference):
    """Score E27-style predictions and their ID-reset control with complete tracks.

    frames: keyframe metadata, including a zero-based raw frame index per agent.
    local/reference: {agent: [N, 4, 4]} in the same chronological frame order.
    Inputs with tracking resets require explicit failure reporting by the caller.
    """
    if set(predictions) != set('ABCDER') or set(local) != set(reference) or len(local) < 2:
        raise ValueError('Need all six arms and the same agents on both sides')
    local, reference = [{r: _track(v) for r, v in group.items()} for group in (local, reference)]
    counts = {r: len(v) for r, v in reference.items()}
    if any(len(local[r]) != n for r, n in counts.items()):
        raise ValueError('Missing odometry or reference frames')
    data, truth, indices = {}, {}, {r: {} for r in counts}
    for f in frames:
        key, r, i = f['id'], f['robot_id'], f['index']
        if (key in data or r not in indices or not isinstance(i, (int, np.integer))
                or not 0 <= i < counts[r] or i in indices[r] or not np.isfinite(f['arrival_s'])):
            raise ValueError('Invalid keyframe metadata')
        data[key], truth[key], indices[r][i] = f, reference[r][i], key
    arms, hits = {}, {}
    for k in 'ABCDER':
        pred = predictions[k]
        if (set(pred['poses']) != set(data)
                or sorted(r for group in pred['components'] for r in group) != sorted(counts)):
            raise ValueError('Incomplete optimized graph')
        grades = {}

        def classify(q, t, transform):
            if (q, t) not in grades:
                delta = error(transform, np.linalg.inv(truth[t]) @ truth[q])
                grades[q, t] = outcome(delta, .10)
            return grades[q, t]

        result, hits[k] = summary(pred, data, classify, truth)
        result.update(_links(pred, data, grades, counts))
        result['queries'] = len(pred['queries'])
        dense = {r: _propagate(local[r], {i: pred['poses'][key] for i, key in keys.items()})
                 for r, keys in indices.items()}
        result.update(_metrics(dense, reference, len(pred['components']) == 1))
        arms[k] = result
    changes = {a+'-'+b: dict(gained=len(hits[b]-hits[a]), lost=len(hits[a]-hits[b]))
               for a, b in ('AB', 'BC', 'CD', 'DE', 'RE')}
    return dict(agents=counts, keyframes={r: len(ids) for r, ids in indices.items()},
                possible_pairs=comb(len(counts), 2), arms=arms, changes=changes,
                local=_metrics(local, reference, False))

"""Evaluate alternatives to an *existing* automatic cross-rover alignment.

No map poses, clock synchronisation, labels, colour assumptions, or GT. A loop
is a verified camera-to-camera measurement; this function never runs retrieval
or edits evidence. The live owner applies the policy only in automatic mode.
"""
from __future__ import annotations

import numpy as np

from collab_geometry import valid_transform


# Deliberately conservative engineering defaults, not calibrated probabilities.
BASELINE_M = .45
MAX_EDGES = 128
# Bound the retained/active representatives, not the support count. If one
# hypothesis once accumulated eight witnesses, a challenger with ten must
# still be able to win. Computation is bounded above by MAX_EDGES.
MAX_REPRESENTATIVES = 8
WITHDRAW_SUPPORT = 2
SWITCH_SUPPORT = 3
SWITCH_MARGIN = 2


def _sample(items, count):
    """Deterministic coverage of the evidence history, including both ends."""
    if len(items) <= count:
        return items
    return [items[i] for i in np.linspace(0, len(items)-1, count, dtype=int)]


def _matrices(poses_a, poses_b, relations, distance_a, distance_b, keys_a, keys_b):
    """Compare transform predictions at *measured cameras*, not odom origins.

    relations[i] maps rover B's local frame into A's. E[i,j] is a positional
    error at capture j, comparing i's hypothesis to j's own prediction.
    Check both cameras, both capture pairs, and rotation. Tolerances grow with
    intervening odometry, but never without bound.
    """
    relations = np.stack(relations)
    a, b = np.stack(poses_a), np.stack(poses_b)
    def positioned(poses, transform):
        pred = np.einsum('iab,jb->ija', transform[:, :3, :3], poses[:, :3, 3]) + transform[:, None, :3, 3]
        ref = pred[np.arange(len(pred)), np.arange(len(pred))]
        e = np.linalg.norm(pred-ref[None, :, :], axis=2)
        return np.maximum(e, e.T)
    pos = np.maximum(positioned(b, relations), positioned(a, np.linalg.inv(relations)))
    rot = relations[:, :3, :3].reshape(-1, 9)
    angles = np.degrees(np.arccos(np.clip((rot @ rot.T-1)*.5, -1., 1.)))
    traveled = (np.abs(np.subtract.outer(distance_a, distance_a)) +
                np.abs(np.subtract.outer(distance_b, distance_b)))*.5
    pos_limit = np.minimum(.90, .18+.12*traveled)
    ang_limit = np.minimum(18., 7.+1.8*traveled)
    compatible = (pos <= pos_limit) & (angles <= ang_limit)
    # Borderline discontinuities are not strong contrary evidence.
    conflict = (pos > 1.7*pos_limit) | (angles > 1.7*ang_limit)
    def separation(p):
        xyz = p[:, :3, 3]
        return np.linalg.norm(xyz[None, :, :]-xyz[:, None, :], axis=2)
    # Require fresh captures on both sides; only one rover has to translate.
    independent = ((np.maximum(separation(a), separation(b)) >= BASELINE_M) &
                   np.not_equal.outer(keys_a, keys_a) & np.not_equal.outer(keys_b, keys_b))
    return compatible, conflict, independent


def decide_revision(keyframes, constraints, sessions, prior=None):
    """Return keep, withdraw or switch for exactly two current source sessions.

    A withdrawal latches across updates (including replay) via `prior`. Leave
    the incumbent graph alone on `keep`; suppress legacy bootstrap while
    `hold` is set. On `switch`, use only `selected` automatic loop edges for
    this pair. Never remove rejected evidence, apply across sessions, edit
    anchors or override operator pins. Returns only JSON-native diagnostics.
    """
    sessions = sorted(sessions)
    if len(sessions) != 2 or len(set(sessions)) != 2:
        raise ValueError('Revision requires two distinct source sessions')
    prior = prior if isinstance(prior, dict) and prior.get('sessions') == sessions else {}
    hold = bool(prior.get('hold'))
    memory = list(prior.get('incumbent_witnesses', ()))[:MAX_REPRESENTATIVES] if hold else []
    pending = prior.get('pending') if hold else None
    if not (isinstance(pending, dict) and isinstance(pending.get('witnesses'), list)
            and 1 <= len(pending['witnesses']) <= MAX_REPRESENTATIVES and
            all(isinstance(i,str) for i in pending['witnesses']) and
            isinstance(pending.get('watermark_ns'), dict) and
            all(type(pending['watermark_ns'].get(s)) is int for s in sessions)):
        pending = None
    result = dict(action='keep', reason='no_incumbent', hold=hold, challenged=False,
                  selected=[], families=[], incumbent_support=0, challenger_support=0,
                  incumbent_witnesses=memory, sessions=sessions, eligible=0, compared=0,
                  budget_limited=False, pending=pending)
    groups = set(sessions)
    entries = []
    for key, e in constraints.items():
        if e.get('kind') != 'loop' or {e.get('target_session'), e.get('source_session')} != groups:
            continue
        if e.get('operator_decision') and e.get('active'):
            return dict(result, reason='operator_pin')
        if e.get('operator_decision') or e.get('state') == 'rejected':
            continue
        i, j = e['target_frame'], e['source_frame']
        target, source = keyframes.get(i), keyframes.get(j)
        if (not target or not source or target['source_id'] != e['target_session'] or
                source['source_id'] != e['source_session'] or
                e.get('T_targetcamera_sourcecamera') is None):
            # Never replace a live transform we could not actually compare.
            if e.get('active'):
                return dict(result, reason='unscorable_active_measurement')
            continue
        reverse = target['source_id'] != sessions[0]
        if reverse:
            i, j = j, i
        entries.append((key, i, j, reverse, e))
    result['eligible'] = len(entries)
    if not hold and not any(v[4].get('active') for v in entries):
        return result
    if not entries:
        return dict(result, reason='waiting_for_new_evidence')
    # Preserve both incumbent and unused measurements across the available time
    # span; cap work even when a long stationary sequence generated many loops.
    entries.sort(key=lambda v: (max(keyframes[v[1]]['stamp_ns'], keyframes[v[2]]['stamp_ns']), v[0]))
    if len(entries) > MAX_EDGES:
        protected = set(memory) | set(pending['witnesses'] if pending else ())
        frozen = [v for v in entries if v[0] in protected]
        old = [v for v in entries if v[4].get('active') and v[0] not in protected]
        new = [v for v in entries if not v[4].get('active') and v[0] not in protected]
        space = MAX_EDGES-len(frozen)
        reserve = min(len(old), max(space//2, space-len(new)))
        entries = frozen + _sample(old, reserve) + _sample(new, space-reserve)
        result['budget_limited'] = True
    result['compared'] = len(entries)
    paths, poses, watermark = {}, {}, {}
    for session in sessions:
        frames = sorted((f for f in keyframes.values() if f['source_id'] == session),
                        key=lambda f: (f['stamp_ns'], f['id']))
        watermark[session] = int(frames[-1]['stamp_ns'])
        distance = 0.
        previous = None
        for f in frames:
            p = np.asarray(f['T_local_camera'], dtype=float)
            if previous is not None:
                distance += float(np.linalg.norm(p[:3, 3]-previous[:3, 3]))
            paths[f['id']], poses[f['id']], previous = distance, p, p
    transforms, aa, bb = [], [], []
    for key, i, j, reverse, e in entries:
        z = valid_transform(e['T_targetcamera_sourcecamera'])
        transforms.append(poses[i] @ (np.linalg.inv(z) if reverse else z) @ np.linalg.inv(poses[j]))
        aa.append(i)
        bb.append(j)
    compatible, conflict, independent = _matrices(
        [poses[i] for i in aa], [poses[j] for j in bb], transforms,
        [paths[i] for i in aa], [paths[j] for j in bb], aa, bb)
    votes = compatible & independent
    ids = [v[0] for v in entries]
    active = [i for i,v in enumerate(entries) if v[4].get('active')]
    former = active or [i for i,k in enumerate(ids) if k in memory]
    # Greedy complete-link witness sets, one seed per edge. No chaining weak
    # bridges, no rewards for 100 near-identical observations. This is not an
    # exact maximum-clique solver. Ties use stable IDs, never receipt order.
    order = sorted(range(len(ids)), key=lambda i: (-int(votes[i].sum()), ids[i]))
    rank = np.asarray(order)
    def build(seed):
        witnesses = [seed]
        avail = votes[seed, rank].copy()
        while avail.any():
            j = order[int(np.argmax(avail))]
            witnesses.append(j)
            avail &= votes[j, rank]
        return tuple(sorted(witnesses, key=lambda i: ids[i]))
    proposals = [build(i) for i in range(len(ids))]
    def ranked(cliques):
        return sorted(set(cliques), key=lambda c: (-len(c), tuple(ids[i] for i in c)))
    def different(a, b):
        # The complete witness sets must disagree clearly, not just one edge
        # on the boundary between two drifting predictions.
        return bool(np.all(conflict[np.ix_(a, b)]))
    def describe(c):
        # Spaced capture order among independent sites, independent of table
        # insertion. A hundred loops should not be switched on simultaneously.
        history = sorted(c, key=lambda i: (max(keyframes[aa[i]]['stamp_ns'],
                                               keyframes[bb[i]]['stamp_ns']), ids[i]))
        return dict(support=len(c), witnesses=[ids[i] for i in _sample(history, MAX_REPRESENTATIVES)])
    incumbent = ranked(proposals[i] for i in former)[0] if former else ()
    hypotheses = ranked(proposals)
    alternatives = [c for c in hypotheses if not incumbent or different(c, incumbent)]
    rival = alternatives[0] if alternatives else ()
    result.update(incumbent_witnesses=describe(incumbent)['witnesses'], incumbent_support=len(incumbent),
                  challenger_support=len(rival), reason='incumbent_retained')
    families = [incumbent] if incumbent else []
    for c in alternatives:
        if all(different(c, f) for f in families):
            families.append(c)
            if len(families) >= 3:
                break
    result['families'] = [describe(f) for f in families]
    result['challenged'] = len(rival) >= WITHDRAW_SUPPORT
    if not hold and (not result['challenged'] or len(rival) < len(incumbent)):
        return result
    # A single extra observation should not flip an anchored map. Wrong but
    # internally consistent stationary aliases have only one independent vote.
    winner = hypotheses[0]
    # Withdraw only for clear contradiction, but do not switch *to* a family
    # if another sizeable set fails even the ordinary compatibility check.
    runner = next((c for c in hypotheses if not np.all(compatible[np.ix_(winner, c)])), ())
    decisive = len(winner) >= SWITCH_SUPPORT and len(winner) >= len(runner)+SWITCH_MARGIN
    # This prefix produces a PREDICTION, never its own confirmation. Stamp the
    # maximum capture already available on *each* rover, not when the newest
    # matching job completed. Later-running historical jobs cannot ratify it.
    if decisive and (hold or (incumbent and different(winner, incumbent))):
        representatives = describe(winner)['witnesses']
        frozen = tuple(ids.index(k) for k in (pending['witnesses'] if pending else ()) if k in ids)
        retained = bool(pending and len(frozen) == len(pending['witnesses']) and
                        np.all(compatible[np.ix_(winner, frozen)]))
        fresh = []
        if retained:
            marks = pending['watermark_ns']
            fresh = [i for i in range(len(ids)) if keyframes[aa[i]]['stamp_ns'] > marks[sessions[0]]
                     and keyframes[bb[i]]['stamp_ns'] > marks[sessions[1]]]
        contradicted = any(np.all(conflict[i, frozen]) for i in fresh)
        if retained and not contradicted:
            confirmers = [i for i in fresh if np.all(votes[i, frozen])
                          and np.all(compatible[i, winner])]
            if confirmers:
                witness = min(confirmers, key=lambda i: ids[i])
                # Use the frozen independent supports plus the tested
                # prediction, not other unchecked links from the new batch.
                representatives = list(pending['witnesses'])[:MAX_REPRESENTATIVES-1] + [ids[witness]]
                return dict(result, action='switch', hold=False, pending=None, selected=representatives,
                            incumbent_witnesses=representatives, reason='prospectively_confirmed_alignment')
        else:
            pending = dict(witnesses=representatives,watermark_ns=watermark)
        return dict(result, action='keep' if hold else 'withdraw', hold=True, pending=pending,
                    reason='pending_reset_by_contradiction' if contradicted else 'awaiting_fresh_prediction_check')
    if not hold:
        return dict(result, action='withdraw', hold=True, pending=None, reason='competing_independent_alignments')
    # If a rival catches up, stop claiming this is still a pending prediction.
    return dict(result, hold=True, pending=None, reason='awaiting_dominant_alignment')

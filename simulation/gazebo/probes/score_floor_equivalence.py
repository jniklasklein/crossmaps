"""Terminal same-frame paired replay of reversible, source-local floor aliases.

Predictions use archived RGB-D, raw IDs and *source-local estimated* poses.
Only after the predicted pairs are frozen, judge their endpoints on Gazebo
surface IDs and report changes in pairwise capture continuity. No claim about
unseen rooms, furnishings, or cross-rover recall follows from these numbers.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from score_recorded_shared_ids import original_camera
from score_entities import BACKGROUND, classify, surface_votes
from object_truth import ObjectTruth
from collab_floor_equivalence import FloorEquivalenceCache, floor_equivalences


def evaluate(d):
    d = Path(d)
    cohort = json.loads((d / 'probe-keyframe-truth.json').read_bytes())
    if not (cohort['run_id'] == d.name and 0 < len(cohort['frames']) ==
            cohort['associated'] == cohort['retained'] <= 2048):
        raise ValueError('Expected a bounded, explicitly identified complete cohort')
    indexed = cohort['frames']
    fs = []
    for fid in indexed:
        f = original_camera(d, indexed, fid)
        f.pop('camera_ownership', None)
        f['surfaces'] = [s for s in f['surfaces'] if str(s.get('entity_id', '')).startswith('floor:')]
        fs.append(f)
    fs.sort(key=lambda f: (f['stamp_ns'], f['id']))
    cache = FloorEquivalenceCache()
    start = perf_counter()
    floor_equivalences(fs[:-1], cache=cache)
    cold = perf_counter() - start
    start = perf_counter()
    edges = floor_equivalences(fs, cache=cache)
    append = perf_counter() - start
    start = perf_counter()
    if edges != floor_equivalences(fs, cache=cache):
        raise ValueError('Cache instability')
    warm = perf_counter() - start
    canon = {(e['robot_id'], e['session_id'], u): e['canonical_local_id'] for e in edges for u in e['local_ids']}

    # Judge starts here. Ground-truth poses are never present in estimator frames.
    judge = ObjectTruth.from_sdf(d / 'world' / 'crossmaps_lab.sdf', physical_surfaces=True)
    rows, masks = defaultdict(list), defaultdict(list)
    witness_ids = {w['frame_id'] for e in edges for w in e['witnesses']}
    witnesses = {}
    from collab_floor_tracks import _floor_mask, recorded_floor_overlay
    for f in fs:
        if not f['surfaces'] and f['id'] not in witness_ids:
            continue
        T = np.asarray(indexed[f['id']]['T_world_camera'])
        labels = judge.label(f['depth'], f['K'], T, stride=4)
        if f['id'] in witness_ids:
            m = _floor_mask(f['depth'], f['K'], f['T_camera_base'])
            p = m[2]
            votes = surface_votes(p, f['depth'], f['K'], labels, judge.instances, 4)
            witnesses[f['id']] = dict(majority=classify(votes, len(p))[0], known=dict(votes), samples=len(p))
        for s in f['surfaces']:
            p = s['points_camera']
            votes = surface_votes(p, f['depth'], f['K'], labels, judge.instances, 4)
            truth, kind = classify(votes, len(p))
            u = str(s['entity_id'])
            rows[f['robot_id'], f['session_id']].append((f['id'], u, canon.get((f['robot_id'], f['session_id'], u), u),
                                                        truth if kind == 'object' else None))
            # A separate measurement: actual footprint pixels at the *same*
            # native locations as the oracle labels, not nearest-neighbor
            # votes on sparse 3D support. Reject missing or impure captures.
            overlay = recorded_floor_overlay(f)
            truth = None
            if overlay is not None and overlay[0] == u:
                labs = labels[overlay[1][::4, ::4]]
                ids, n = np.unique(labs[labs >= 0], return_counts=True)
                vs = Counter({judge.instances[int(i)] if i else BACKGROUND: int(c) for i, c in zip(ids, n)})
                name, grade = classify(vs, len(labs))
                truth = name if grade == 'object' else None
            masks[f['robot_id'], f['session_id']].append((f['id'], u, canon.get((f['robot_id'], f['session_id'], u), u), truth))
    return dict(run=d.name, captures=len(fs), equivalences=edges, witness_truth=witnesses,
                sparse_floor_capture_pairs=pair_scores(rows),
                measured_mask_floor_capture_pairs=pair_scores(masks), timing_seconds=dict(
                    cold_first_n_minus_one=round(cold, 4), append_one=round(append, 4),
                    warm_same_cohort=round(warm, 4)))


def pair_scores(rows):
    scores = {}
    for (r, sid), obs in sorted(rows.items()):
        counts = Counter(eligible=0, raw_correct=0, alias_correct=0, alias_wrong=0, new_correct=0, new_wrong=0)
        for (fid, a, ca, g), (pid, b, cb, h) in combinations(obs, 2):
            if fid == pid or g is None or h is None:
                continue
            counts['eligible'] += (g == h)
            counts['raw_correct'] += (a == b and g == h)
            counts['alias_correct'] += (ca == cb and g == h)
            counts['alias_wrong'] += (ca == cb and g != h)
            counts['new_correct'] += (a != b and ca == cb and g == h)
            counts['new_wrong'] += (a != b and ca == cb and g != h)
        scores[r + '/' + sid] = dict(**counts, raw_tracks=len({a for _, a, _, _ in obs}),
                                     canonical_tracks=len({ca for _, _, ca, _ in obs}),
                                     unscored_captures=sum(g is None for _, _, _, g in obs),
                                     truth_objects=sorted({g for _, _, _, g in obs if g}))
    return scores


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path, nargs='+')
    print(json.dumps([evaluate(d) for d in p.parse_args().run], indent=2))

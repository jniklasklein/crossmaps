"""E20: can two direct, track-disjoint graph fits confirm an encounter?

Only scoring accesses labels. The paired schedule can see both complete
sequences and spends the same request *count*, not equal compute or bytes.
No transferred pose or E18 measurement may vote in the graph-only arms.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations, permutations
import json
from math import cos, radians
from pathlib import Path

import cv2
import numpy as np

from benchmark_alignment import Trial
from full_data import file_hash, write
from full_fusion import CONFIG
from full_rescue import Bank
from full_rescue_score import agreements, verdict
from graph_proposal19 import local_graphs
from graph_request19 import rerank
from graph_rules19 import models, quality, rigid, seed_arms, transform
from graph_score19 import camera, check_tracks
from paired_images import frame
from paired_prepare import ORDER


DISTANCE = CONFIG['transform_agreement_translation']
COS_ANGLE = cos(radians(CONFIG['transform_agreement_rotation_deg']))
POLICIES = ('reuse', 'fresh', 'disjoint')


def cycle_errors(M, N, query_points, peer_points):
    """Two T_peer<-query motions. Max disagreement over the four endpoints.

    Both point arrays are 2x4 homogeneous columns stacked by row. Compare
    positions in metres, not translations extrapolated to a remote origin.
    """
    def deviation(A, B, points):
        return np.linalg.norm(points @ (A-B)[:3].T, axis=1).max()

    return (np.linalg.norm((M-N)[:3, 3]),
            max(deviation(M, N, query_points),
                deviation(np.linalg.inv(M), np.linalg.inv(N), peer_points)))


def links(fits, tracks, views, trial):
    """Build the support graph once. Track sets have the same ordering
    within a lane, regardless of which robot is asking.
    """
    centres = {key: v['T_local_camera'] for key, v in views.items()}
    motions = {(q, t): centres[t] @ T @ np.linalg.inv(centres[q])
               for (q, t), T in fits.items()}
    edges = {(frame, policy): set() for frame in ('local', 'origin') for policy in POLICIES}
    for left, right in combinations(motions, 2):
        u, v = left
        q, t = right
        if len({u, v, q, t}) != 4:
            continue
        M, N = motions[left], motions[right]
        if np.trace(M[:3, :3].T @ N[:3, :3]) < 1 + 2*COS_ANGLE:
            continue
        if not (trial._distinct_views(views[u], views[q]) or
                trial._distinct_views(views[v], views[t])):
            continue
        origin, local = cycle_errors(
            M, N,
            np.stack([centres[k][:, 3] for k in (u, q)]),
            np.stack([centres[k][:, 3] for k in (v, t)]))
        for frame, error in (('origin', origin), ('local', local)):
            if not error <= DISTANCE:
                continue
            edge = frozenset((left, right))
            edges[frame, 'reuse'].add(edge)
            if check_tracks(tracks[left], tracks[right]):
                edges[frame, 'fresh'].add(edge)
                if all(a.isdisjoint(b) for a, b in zip(tracks[left], tracks[right])):
                    edges[frame, 'disjoint'].add(edge)
    return edges


def schedules(order, scores, disjoint):
    """Slot one is immutable. Prioritise both endpoints of closed cycles,
    but do not assume both will get requested. Stable E19 tie policy.
    """
    preferred = {key for edge in disjoint for key in edge}
    # Map to consecutive ranks so priority never alters within-tier ties.
    levels = sorted({(k in preferred, value) for k, value in scores.items()})
    rank = {key: i for i, key in enumerate(levels)}
    priority = {k: rank[k in preferred, value] for k, value in scores.items()}
    return dict(fixed=order, score=rerank(order, scores), paired=rerank(order, priority))


def scheduled_hits(order, edges):
    """Native scan: second fit in request order, then first in history."""
    for j, current in enumerate(order):
        for prior in order[:j]:
            if frozenset((prior, current)) in edges:
                yield prior, current


def _pool(bank, job, folder):
    rows, ids = models(folder, bank, 'flat')
    graphs, owners = local_graphs(bank, job, 30)
    idx = {key: i for i, key in enumerate(bank.centres)}
    if any(not np.array_equal(ids[i, :len(group)], group) for i, group in enumerate(owners)):
        raise ValueError('Different track inventory')
    data = defaultdict(dict)
    for i, row in rows.items():
        if not quality(row):
            continue
        a, b = bank.keys[i]
        j, k = idx[a], idx[b]
        corr = row[11:].astype(int)
        x = np.flatnonzero(corr >= 0)
        y = corr[x]
        if (len(x) != row[5] or len(set(y)) != len(y) or
                x.max() >= len(graphs[j]) or y.max() >= len(graphs[k])):
            raise ValueError('Invalid correspondences')
        tracks = set(ids[j, x]), set(ids[k, y])
        stable = row[5] >= 6 and row[10] <= .18
        margin = (row[10] <= .18 and row[6] - row[7] > 1 and
                  rigid(graphs[j][x, :2], graphs[k][y, :2]))
        for q, t in ((a, b), (b, a)):
            lane = bank.centres[q]['name'], bank.centres[t]['name']
            data[lane][q, t] = dict(pose=camera(bank, i, transform(row), q),
                                     tracks=tracks, score=row[6], stable=stable, margin=margin)
    return data


def _controls(order, baseline, visual, pool, views, trial):
    """Reconstruct E18 and E19's two guarded controls in each direction."""
    margin = {k: p for k, p in pool.items() if p['margin'] and k not in baseline}
    alternate = rerank(order, {k: p['score'] for k, p in margin.items()})
    original = set(order)
    for name, requests in (('e18', order), ('e19', order), ('e19_request', alternate)):
        fits, extra = {}, {}
        for key in requests:
            if key in visual and key in original:
                fits[key] = visual[key]
            elif key in baseline:
                fits[key] = baseline[key]
            elif name != 'e18' and key in margin:
                fits[key] = margin[key]['pose']
                extra[key] = margin[key]['tracks']
        hits = [(a, b) for a, b in agreements(requests, fits, views, trial)
                if a not in extra or b not in extra or
                (len(set(a + b)) == 4 and check_tracks(extra[a], extra[b]))]
        yield name, requests, fits, hits


def predict(bank, job, folder, e18):
    """Seal both whole-archive predictions and schedules without references."""
    trial = Trial(CONFIG, 'global', {})
    views = {}
    for key, c in bank.centres.items():
        f = dict(frame(job/'data', c), surfaces=[], T_local_camera=c['camera'])
        trial._cache_features(f)
        views[key] = dict(T_local_camera=c['camera'], _view_thumbnail=f['_view_thumbnail'])
    candidates = _pool(bank, job, folder)
    baseline = defaultdict(dict)
    for i, T in e18.items():
        a, b = bank.keys[i]
        for q, t in ((a, b), (b, a)):
            lane = bank.centres[q]['name'], bank.centres[t]['name']
            baseline[lane][q, t] = camera(bank, i, T, q)
    lanes = bank.blind['links']
    if [(r['query'], r['peer']) for r in lanes] != list(permutations(ORDER, 2)):
        raise ValueError('Different drive order')
    result = {k: defaultdict(dict) for k in ('global', 'dual')}
    for r in lanes:
        lane = r['query'], r['peer']
        pool = candidates[lane]
        visual = {tuple(v['keys']): np.asarray(v['camera']) for v in r['verified']}
        orders = {k: list(map(tuple, r['order'][k])) for k in result}
        for ranking, order in orders.items():
            for name, requests, fits, hits in _controls(
                    order, baseline[lane], visual, pool, views, trial):
                swaps = len(set(requests) - set(order))
                result[ranking][name][lane] = len(requests), swaps, fits, hits
        for arm in ('quality', 'stable'):
            selected = {k: p for k, p in pool.items() if arm == 'quality' or p['stable']}
            poses = {k: p['pose'] for k, p in selected.items()}
            tracks = {k: p['tracks'] for k, p in selected.items()}
            scores = {k: p['score'] for k, p in selected.items()}
            edges = links(poses, tracks, views, trial)
            for ranking, order in orders.items():
                plans = schedules(order, scores, edges['local', 'disjoint'])
                for plan, requests in plans.items():
                    swaps = len(set(requests) - set(order))
                    fits = {k: poses[k] for k in requests if k in poses}
                    for (reference, guard), support in edges.items():
                        name = '_'.join((arm, plan, reference, guard))
                        hits = list(scheduled_hits(list(fits), support))
                        result[ranking][name][lane] = len(requests), swaps, fits, hits
    return result


def severity(errors):
    """Distinct directed failures among agreements, not all wrong requests."""
    report = dict(directed_fits=len(errors))
    if errors:
        for field in ('m', 'deg', 'distance'):
            values = [x[field] for x in errors.values()]
            report[field] = [round(min(values), 6), round(max(values), 6)]
        report['pass_when_inverted'] = sum(bool(x['reverse_ok']) for x in errors.values())
    return report


def score(predictions, ev):
    report = {}
    for ranking, arms in predictions.items():
        results = report[ranking] = {}
        accepted = {}
        for name, lanes in arms.items():
            total = Counter()
            drive_pairs = accepted[name] = set()
            bad_first, bad_all = {}, {}
            for lane, (requests, swaps, fits, hits) in lanes.items():
                total['requests'] += requests
                total['swaps'] += swaps
                rows = {(q, t): ev.judge(t, q, T, camera=True)
                        for (q, t), T in fits.items() if q in ev.known and t in ev.known}
                labels = {key: rows.get(key, {}).get('ok') for key in fits}
                total.update('fit_' + verdict([x]) for x in labels.values())
                decisions = [verdict([labels[a], labels[b]]) for a, b in hits]
                total.update('all_' + d for d in decisions)
                for j, hit in enumerate(hits):
                    for key in hit:
                        if key in rows and not rows[key]['ok']:
                            if key not in bad_all:
                                q, t = key
                                back = ev.judge(q, t, np.linalg.inv(fits[key]), camera=True)
                                bad_all[key] = dict(rows[key], reverse_ok=back['ok'])
                            if j == 0:
                                bad_first[key] = bad_all[key]
                first = decisions[0] if decisions else 'none'
                total['first_' + first] += 1
                if first == 'correct':
                    drive_pairs.add(frozenset(lane))
            if len(lanes) != 30 or total['requests'] != 6000:
                raise ValueError('Different blind schedule')
            fields = {stage + '_' + k: total[stage + '_' + k]
                      for stage in ('fit', 'first', 'all') for k in ('correct', 'wrong', 'unknown')}
            results[name] = dict(fields, first_none=total['first_none'],
                                 requests=total['requests'], swaps=total['swaps'],
                                 failed_first=severity(bad_first), failed_all=severity(bad_all),
                                 distinct_correct=len(drive_pairs))
        for name, covered in accepted.items():
            for ref in ('e18', 'e19', 'e19_request'):
                for change, pairs in (('new', covered - accepted[ref]),
                                      ('lost', accepted[ref] - covered)):
                    key = change + '_vs_' + ref
                    results[name][key] = len(pairs)
                    results[name][key + '_pairs'] = sorted(sorted(pair) for pair in pairs)
    return report


def run(bank, ev, job, folder, e18):
    """Return JSON aggregates for the two archived retrieval schedules."""
    return score(predict(bank, job, folder, e18), ev)


def evaluate(job, flags, folder, structure, neighbours, depth, labels, baseline, previous):
    from graph_score20 import reference

    cv2.setNumThreads(1)
    bank = Bank(job)
    e18 = seed_arms(bank, flags, structure, neighbours)['e18']
    decisions = predict(bank, job, folder, e18)
    # Only the scoring step may see the eligible pairs or the reference poses.
    ev, prior = reference(bank, job, flags, folder, structure, neighbours, depth,
                          labels, baseline, previous)
    result = score(decisions, ev)
    for ranking, arms in result.items():
        for key, old in (('e18', 'e18'), ('e19', 'margin'), ('e19_request', 'margin_request')):
            rows = prior['blind'][ranking][old]
            for field, prefix in (('fit_', ''), ('first_', 'guard_first_'), ('all_', 'guard_all_')):
                for outcome in ('correct', 'wrong', 'unknown'):
                    if arms[key][field + outcome] != rows.get(prefix + outcome, 0):
                        raise ValueError('Different control: ' + key)
            # E19 distinct_correct predates its track guard; compare guarded deltas.
            if (arms[key]['swaps'] != rows['swaps'] or
                    arms['e18']['distinct_correct'] != prior['blind'][ranking]['e18']['distinct_correct'] or
                    arms[key]['new_vs_e18'] != rows['guard_new'] or
                    arms[key]['lost_vs_e18'] != rows['guard_lost']):
                raise ValueError('Different control coverage: ' + key)
    return dict(inputs={'e19': file_hash(previous)}, blind=result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('job', 'flags', 'folder', 'structure', 'neighbours', 'depth',
                'labels', 'baseline', 'previous'):
        parser.add_argument(key, type=Path)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--check', type=Path)
    group.add_argument('--out', type=Path)
    args = vars(parser.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = evaluate(**args)
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('Different graph-cycle aggregate')
        print('Reproduced E18, E19 and E20 cycles.')
    else:
        write(out, result)
        print('Scored graph cycles; earlier controls reproduced.')

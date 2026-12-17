"""Independent E29 judge: verify all six arms on all scenes before loading truth.

The eight twin clips supply exclusion bounds only. Never count them as true
contacts, pool them with indoor teams, or infer success from a lack of errors.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np

from collab_evaluation import error, rigid
from indoor_evaluate28 import reference
from indoor_predict28 import SCENES, stream
from indoor_score28 import score_scene
from indoor_study28 import check
import scene_maze27 as twins
from scene_replay27 import digest
from scene_score27 import outcome, summary


ARMS = ('A', 'H', 'Q', 'AL', 'HL', 'QL')
PER_VIEW = 128*1024
ANGLES = ('0_45', '45_90', '90_135', '135_180')
CONTRASTS = [(a+s, b+s) for s in ('', 'L') for a, b in ('AH', 'HQ', 'AQ')]
GROUPS = dict(indoor=SCENES,
              aria=[s for s in SCENES if s.startswith('room')],
              transfer=[s for s in SCENES if not s.startswith('room')],
              hold=[s for s in twins.CLIPS if s.endswith('_hold')],
              moving=[s for s in twins.CLIPS if s.endswith('_moving')])


def _read(folder, code):
    raw = (folder/'seal.json').read_bytes()
    seal = json.loads(raw)
    if (seal['name'] != folder.name or seal['code'] != code
            or set(seal['hashes']) != set(ARMS)):
        raise ValueError(f'Wrong scene, code or arm inventory: {folder.name}')
    preds = {}
    for arm in ARMS:
        body = (folder/(arm+'.json')).read_bytes()
        if sha256(body).hexdigest() != seal['hashes'][arm]:
            raise ValueError(f'Changed prediction: {folder.name}/{arm}')
        preds[arm] = json.loads(body)
    return seal, sha256(raw).hexdigest(), preds


def _validate(frames, preds):
    views = {f['id']: f for f in frames}
    owners = {f['robot_id'] for f in frames}
    cap = PER_VIEW*len(frames)*(len(owners)-1)
    released = {r:min(f['arrival_s'] for f in frames if f['robot_id']==r) for r in owners}
    expected = {(f['id'],r) for f in frames for r,t in released.items()
                if r != f['robot_id'] and t <= f['arrival_s']}
    schedule = None
    for arm,pred in preds.items():
        if (set(pred['poses']) != views.keys()
                or sorted(r for group in pred['components'] for r in group) != sorted(owners)):
            raise ValueError('Missing views or agents')
        if (pred['bytes'] != sum(pred['wire'].values())
                or any(not isinstance(n, int) or n < 0 for n in pred['wire'].values())):
            raise ValueError('Wire totals disagree')
        if arm.endswith('L') and pred['bytes'] > cap:
            raise ValueError('Exceeded total byte budget')
        order, requested = [], set()
        for q, peer, targets in pred['queries']:
            order.append((q, peer))
            if (q, peer) not in expected or len(targets) > 2 or len(set(targets)) != len(targets):
                raise ValueError('Invalid opportunity or candidate list')
            for t in targets:
                if (t not in views or views[t]['robot_id'] != peer
                        or views[t]['arrival_s'] > views[q]['arrival_s']):
                    raise ValueError('Wrong peer or future request')
                requested.add((q, t))
        if (len(order) != len(expected) or set(order) != expected
                or (schedule is not None and schedule != order)
                or any(views[q]['arrival_s'] > views[q2]['arrival_s']
                       for (q,_),(q2,_) in zip(order, order[1:]))):
            raise ValueError('Missing, repeated or reordered query opportunities')
        schedule = order
        fits = {(f['q'],f['t']): f['T'] for f in pred['fits']}
        if (len(fits) != len(pred['fits']) or not fits.keys() <= requested
                or any((q,t) not in fits or not np.array_equal(fits[q,t],T)
                       for q,t,T in pred['rows'])):
            raise ValueError('Unrequested or inconsistent fit')
    # Mode estimates are made from summary packets, not purchased frames.
    # The latest peer receipt is an exposure anchor, not a match target.
    modes = preds['Q']['modes']
    if [(q,r) for q,r,_,_ in modes] != schedule:
        raise ValueError('Mode inventory differs from query opportunities')
    for q,r,fid,poses in modes:
        if (len(poses) > 3 or fid != next(f['id'] for f in reversed(frames)
                if f['robot_id'] == r and f['arrival_s'] <= views[q]['arrival_s'])):
            raise ValueError('Invalid number of modes or stale/future anchor')
        for T in poses:
            rigid(T)


def _sealed(indoor, output, code):
    # Keep verified copies. Do not reopen prediction files between scoring
    # scenes; a changed file must not affect any decision after labels open.
    checked = {}
    for name in (*SCENES, *twins.CLIPS):
        seal, receipt_hash, preds = _read(output/name, code)
        if name in SCENES:
            frames, local, receipt = stream(indoor/name, images=False)
        else:
            frames, _, receipt = twins.load(name, None)
            local = None
        if seal['inputs'] != json.loads(json.dumps(receipt)):
            raise ValueError('Different observations or receipt: '+name)
        _validate(frames, preds)
        checked[name] = frames, local, receipt, preds, seal, receipt_hash
    return checked


def _placement_scores(modes, poses, truth):
    """Grade coarse transforms before either request, never feed back into search."""
    counts = dict(queries=len(modes), placed=0, multiple=0,
                  top1_10cm_5deg=0, any_10cm_5deg=0,
                  top1_50cm_15deg=0, any_50cm_15deg=0)
    for q,_,fid,placements in modes:
        if not placements:
            continue
        counts['placed'] += 1
        counts['multiple'] += int(len(placements)>1)
        expected = np.linalg.inv(truth[fid]) @ truth[q]
        peer_from_local = np.linalg.inv(poses[fid])
        errors = [error(peer_from_local @ T @ poses[q], expected) for T in placements]
        for label,metres,degrees in [('10cm_5deg',.10,5.),('50cm_15deg',.50,15.)]:
            good = [d<=metres and a<=degrees for d,a in errors]
            counts['top1_'+label] += int(good[0])
            counts['any_'+label] += int(any(good))
    return counts


def _viewpoints(pred, truth):
    """Selected checks, not recall: cameras never requested are unobserved.

    Bin the true angle between optical +Z axes at each capture. Lower ends
    are inclusive, 180° belongs to the last bin. A query–peer hit counts
    once per bin; it can occur in two bins, so never sum hit columns for
    overall coverage. Both summary-cached and newly measured pairs count.
    """
    kept = {(q,t):outcome(error(T, np.linalg.inv(truth[t]) @ truth[q]), .10)
            for q,t,T in pred['rows']}
    bins = {k:dict(checks=0, correct=0, wrong=0, hits=0) for k in ANGLES}
    seen = {k:set() for k in ANGLES}
    for q,r,targets in pred['queries']:
        for t in targets:
            dot = float(truth[q][:3,2] @ truth[t][:3,2])
            angle = round(math.degrees(math.acos(max(-1., min(1., dot)))), 9)
            k = ANGLES[min(int(angle // 45),3)]
            bins[k]['checks'] += 1
            if (q,t) in kept:
                status = kept[q,t]
                bins[k][status] += 1
                if status == 'correct':
                    seen[k].add((q,r))
    for k in ANGLES:
        bins[k]['hits'] = len(seen[k])
    return bins, set().union(*seen.values())


def _indoor(preds, frames, local, gt):
    # E28 scores each arm independently. Its labels only determine which
    # contrasts it reports, so rename the slots and rebuild E29 contrasts.
    slots = dict(zip('ABCDER', ARMS, strict=True))
    result = score_scene({k: preds[a] for k,a in slots.items()}, frames, local, gt)
    result['arms'] = {a: result['arms'][k] for k,a in slots.items()}
    truth = {f['id']: gt[f['robot_id']][f['index']] for f in frames}
    poses = {f['id']: local[f['robot_id']][f['index']] for f in frames}
    result['modes'] = _placement_scores(preds['Q']['modes'], poses, truth)
    hits = {}
    for a in ARMS:
        row = result['arms'][a]
        bins,hits[a] = _viewpoints(preds[a],truth)
        if (len(hits[a]) != row['hits'] or sum(b['checks'] for b in bins.values()) != row['checks']
                or any(sum(b[k] for b in bins.values()) != row['kept'][k] for k in ('correct','wrong'))):
            raise ValueError('Unmatched hit or viewpoint accounting')
        row.update(viewpoints=bins,stats=preds[a]['stats'])
    result['changes'] = {a+'-'+b: dict(gained=len(hits[b]-hits[a]), lost=len(hits[a]-hits[b]),
                                      both=len(hits[a]&hits[b])) for a,b in CONTRASTS}
    result['reference'] = {k:sha256(np.array(v, dtype='<f8').tobytes()).hexdigest()
                           for k,v in gt.items()}
    return result


def _negative(preds, frames, bounds):
    def classify(q, t, T):
        return twins.classify(bounds, q, t, T)
    data = {f['id']: f for f in frames}
    arms = {}
    for k,pred in preds.items():
        row, _ = summary(pred, data, classify, None)
        row.update(queries=len(pred['queries']), wrong_links=int(row['proofs']['wrong'] > 0),
                   stats=pred['stats'])
        arms[k] = row
    return dict(arms=arms, changes=None, possible_pairs=None,
                keyframes=dict(Counter(f['robot_id'] for f in frames)),
                reference={key:sha256(np.array([*p,r], dtype='<f8').tobytes()).hexdigest()
                           for key,(p,r) in bounds.items()})


def _sum_counts(items):
    total = Counter()
    for item in items:
        total.update(item)
    return dict(total)


def totals(runs):
    positive = runs[0]['possible_pairs'] is not None
    if any((run['possible_pairs'] is not None) != positive for run in runs):
        raise ValueError('Do not pool negative controls with indoor routes')
    arms = {}
    for arm in ARMS:
        rows = [run['arms'][arm] for run in runs]
        t = {field:sum(r[field] for r in rows) for field in
             ('bytes','hits','empty','queries','checks','good_links','wrong_links','context_tested')}
        t.update({field:_sum_counts(r[field] for r in rows)
                  for field in ('wire','before','veto','kept','proofs','first','factors','stats')})
        if positive:
            t['viewpoints'] = {k:_sum_counts(r['viewpoints'][k] for r in rows) for k in ANGLES}
            t.update(connected=sum(r['connected_team_s'] is not None for r in rows),
                     supported=sum(r['supported_team_s'] is not None for r in rows))
            # Equal weight per scene as in E28. Never drop disconnected teams.
            for key in ('team_m','mean_agent_m'):
                values = [r['full'][key] for r in rows]
                t[key] = sum(values)/len(values) if None not in values else None
        arms[arm] = t
    return dict(scenes=len(runs), arms=arms,
                possible_pairs=sum(r['possible_pairs'] for r in runs) if positive else None,
                modes=_sum_counts(r['modes'] for r in runs) if positive else None,
                changes={k:_sum_counts(r['changes'][k] for r in runs)
                         for k in runs[0]['changes']} if positive else None)


def evaluate(indoor, output):
    from memory_replay29 import sources
    check()
    code = sources()
    trials = _sealed(indoor, output, code)
    if sources() != code:
        raise ValueError('Protocol changed during preflight')
    results = {}
    for name,(frames,local,receipt,preds,seal,h) in trials.items():
        if name in SCENES:
            row = _indoor(preds, frames, local, reference(name))
        else:
            row = _negative(preds, frames, twins.negative_bounds(name, frames, receipt))
        row.update(seal=h, predictions=seal['hashes'], audit=seal['audit'])
        row['limit_bytes'] = PER_VIEW*len(frames)*(len(row['keyframes'])-1)
        results[name] = row
        print(name, [(a,v['hits'],v['first']['wrong']) for a,v in row['arms'].items()], flush=True)
    return dict(results=results, code=code,
                cohorts={k:totals([results[n] for n in names]) for k,names in GROUPS.items()},
                judge={n:digest(Path(__file__).with_name(n)) for n in
                       ('memory_score29.py','indoor_evaluate28.py','indoor_score28.py',
                        'scene_score27.py','scene_maze27.py','challenge_twins.py','dense_twins.py')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('indoor', type=Path)
    cli.add_argument('output', type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--out', type=Path)
    group.add_argument('--check', type=Path)
    args = cli.parse_args()
    report = evaluate(args.indoor, args.output)
    if args.check:
        if report != json.loads(args.check.read_bytes()):
            raise ValueError('Different E29 scores')
    else:
        with args.out.open('x') as out:
            json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
            out.write('\n')

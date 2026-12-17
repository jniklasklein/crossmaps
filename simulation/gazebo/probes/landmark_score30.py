"""E30 independent judge. Validate matched purchases before opening references.

CL/V/P/G/S must pay for exactly the same packets on every prefix. U/W/X hold
the unlimited two-image requests fixed. On the twin clips a bound can
disprove a measurement; lack of a contradiction is never a true positive.
"""
import argparse
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from collab_evaluation import rigid
from indoor_evaluate28 import reference
from indoor_predict28 import SCENES, stream
from indoor_score28 import score_scene
from indoor_study28 import check
import memory_score29 as prior
import scene_maze27 as twins
from scene_replay27 import digest


ARMS = ('CL', 'V', 'P', 'G', 'U', 'W', 'S', 'X')
CAPPED = ('CL', 'V', 'P', 'G', 'S')
CONTRASTS = ('CL-V', 'CL-P', 'CL-G', 'V-P', 'P-G', 'V-G', 'U-W', 'G-S', 'W-X')
VETO_ONLY = ('CL-V', 'U-W', 'G-S', 'W-X')


def _read(folder, code):
    body = (folder/'seal.json').read_bytes()
    seal = json.loads(body)
    if (seal['name'] != folder.name or seal['code'] != code
            or set(seal['hashes']) != set(ARMS)):
        raise ValueError(f'Wrong scene, code or arm inventory: {folder.name}')
    preds = {}
    for arm in ARMS:
        raw = (folder/(arm+'.json')).read_bytes()
        if sha256(raw).hexdigest() != seal['hashes'][arm]:
            raise ValueError(f'Changed prediction: {folder.name}/{arm}')
        preds[arm] = json.loads(raw)
    return seal, sha256(body).hexdigest(), preds


def _proofs(pred, owner):
    """Canonical exposure pairs, independent of row renumbering by a veto."""
    rows = pred['rows']
    keys = set()
    last = (-1, -1)
    for event in pred['proofs']:
        i, j = event['earlier'], event['now']
        if (type(i) is not int or type(j) is not int or not 0 <= i < j < len(rows)
                or (j, i) <= last):
            raise ValueError('Invalid or out-of-order proof')
        last = j, i
        q, t, _ = rows[i]
        u, v, _ = rows[j]
        if len({q,t,u,v}) != 4 or (owner[q],owner[t]) != (owner[u],owner[v]):
            raise ValueError('Proof must use four captures in one directed lane')
        keys.add((q,t,u,v))
    return keys


def _validate(frames, preds):
    if set(preds) != set(ARMS):
        raise ValueError('Missing policy')
    owner = {f['id']:f['robot_id'] for f in frames}
    times = {f['id']:f['arrival_s'] for f in frames}
    agents = set(owner.values())
    if (len(times) != len(frames) or len(agents) < 2
            or not np.isfinite(list(times.values())).all()):
        raise ValueError('Invalid captures')
    start = {r:min(times[q] for q in owner if owner[q] == r) for r in agents}
    expected = {(q,r) for q in owner for r in agents if owner[q]!=r and start[r]<=times[q]}
    cap = prior.PER_VIEW*len(frames)*(len(agents)-1)
    schedule = None
    fits, retained, proofs, native = {}, {}, {}, {}
    for a in ARMS:
        p = preds[a]
        if (set(p['poses']) != owner.keys() or not all(p['components'])
                or sorted(x for group in p['components'] for x in group) != sorted(agents)):
            raise ValueError('Missing poses or broken component inventory')
        if (type(p['bytes']) is not int or p['bytes'] != sum(p['wire'].values())
                or p['wire'].get('directory', 0) <= 0
                or any(type(n) is not int or n < 0 for n in p['wire'].values())
                or (a in CAPPED and p['bytes'] > cap)):
            raise ValueError('Invalid wire totals or credit')
        order, requested = [], []
        for q, peer, targets in p['queries']:
            order.append((q, peer))
            if ((q, peer) not in expected or len(targets) > 2
                    or len(set(targets)) != len(targets)):
                raise ValueError('Invalid query or candidate list')
            for t in targets:
                if owner.get(t) != peer or times[t] > times[q]:
                    raise ValueError('Wrong peer or future request')
                requested.append((q,t))
        if (len(order) != len(expected) or set(order) != expected
                or (schedule is not None and schedule != order)
                or any(times[q]>times[u] for (q,_),(u,_) in zip(order,order[1:]))):
            raise ValueError('Missing, duplicate or reordered opportunity')
        schedule = order
        measurements = {(f['q'],f['t']): f['T'] for f in p['fits']}
        if (len(measurements) != len(p['fits'])
                or list(measurements) != [pair for pair in requested if pair in measurements]):
            raise ValueError('Unrequested, duplicated or reordered fit')
        for T in measurements.values():
            rigid(T)
        for pair in requested:
            T = measurements.get(pair)
            if native.setdefault(pair,T) != T:
                raise ValueError('Inconsistent native fit for the same check')
        kept = [(f['q'],f['t'],f['T']) for f in p['fits'] if not f['context']['veto']]
        if kept != [tuple(row) for row in p['rows']]:
            raise ValueError('Rows must retain exactly the non-vetoed fits')
        fits[a] = measurements
        retained[a] = {(q,t) for q,t,_ in kept}
        proofs[a] = _proofs(p, owner)

    for a in ARMS:
        control = preds['CL' if a in CAPPED else 'U']
        if preds[a]['wire'] != control['wire']:
            raise ValueError('Unmatched wire charges')
    for key in VETO_ONLY:
        a, b = key.split('-')
        if preds[a]['queries'] != preds[b]['queries'] or not retained[b] <= retained[a]:
            raise ValueError('Veto-only arm changed requests or introduced evidence')
        # A veto-only intervention can only remove the proofs that depended
        # on a dropped measurement. Do not credit silently dropping a proof.
        surviving = {p for p in proofs[a] if p[:2] in retained[b] and p[2:] in retained[b]}
        if proofs[b] != surviving:
            raise ValueError('Proof change not explained by vetoed fits')
        if b in ('S','X'):
            for left, right in zip(preds[a]['fits'], preds[b]['fits'], strict=True):
                old, new = left['context'], right['context']
                if new.get('deferred',False) != (new['veto'] and not old['veto']):
                    raise ValueError('Missing or inconsistent deferral')

    # A geometry success buys context (even if later vetoed). Count it only
    # for the subscriber that actually paid. A swap between two *already*
    # complete entries cannot affect this lane's current or future purchases.
    complete = defaultdict(set)
    for i, (q, peer, base) in enumerate(preds['CL']['queries']):
        lane = complete[owner[q], peer]
        first = preds['U']['queries'][i][2][:1]
        for arm in ('P', 'G'):
            chosen = preds[arm]['queries'][i][2]
            if chosen == base:
                continue
            # A single paid target can be slot two if slot one was too dear.
            if (not first or len(chosen) != len(base) or not base
                    or base[:-1] != chosen[:-1] or base[-1] in first or chosen[-1] in first
                    or base[-1] not in lane or chosen[-1] not in lane):
                raise ValueError('Only a fully cached second check may change')
        lane.update(t for t in base if (q,t) in fits['CL'])


def _sealed(indoor, output, code):
    checked = {}
    for name in (*SCENES, *twins.CLIPS):
        seal, receipt_hash, preds = _read(output/name, code)
        if name in SCENES:
            frames, local, receipt = stream(indoor/name, images=False)
        else:
            frames, _, receipt = twins.load(name, None)
            local = None
        if seal['inputs'] != json.loads(json.dumps(receipt)):
            raise ValueError('Different input receipt: '+name)
        _validate(frames, preds)
        checked[name] = frames, local, receipt, preds, seal, receipt_hash
    return checked


def _indoor(preds, frames, local, gt):
    # E28 accepts exactly six independent policies. Evaluate two passes,
    # discard padding slots, and reconstruct all E30 contrasts from IDs.
    result = score_scene(dict(zip('ABCDER', (preds[a] for a in ARMS[:6]), strict=True)),
                         frames, local, gt)
    extra = score_scene(dict(zip('ABCDER', (preds[a] for a in 'SXPGUW'), strict=True)),
                        frames, local, gt)
    result['arms'] = dict(zip(ARMS, [result['arms'][k] for k in 'ABCDER'] +
                              [extra['arms'][k] for k in 'AB'], strict=True))
    truth = {f['id']:gt[f['robot_id']][f['index']] for f in frames}
    hits = {}
    for a, row in result['arms'].items():
        bins, hits[a] = prior._viewpoints(preds[a],truth)
        if (len(hits[a]) != row['hits'] or sum(b['checks'] for b in bins.values()) != row['checks']
                or any(sum(b[k] for b in bins.values()) != row['kept'][k] for k in ('correct','wrong'))):
            raise ValueError('Unmatched hit or viewpoint accounting')
        row.update(viewpoints=bins,stats=preds[a]['stats'])
    changes = {}
    for key in CONTRASTS:
        a, b = key.split('-')
        changes[key] = dict(gained=len(hits[b]-hits[a]), lost=len(hits[a]-hits[b]),
                            both=len(hits[b]&hits[a]))
    result['changes'] = changes
    result['reference'] = {k:sha256(np.array(v, dtype='<f8').tobytes()).hexdigest()
                           for k,v in gt.items()}
    return result


def _veto_effect(arms):
    # Preflight proves that veto-only arms cannot add a proof. The grade
    # of each retained proof is invariant because its two fits are fixed.
    out = {}
    for key in VETO_ONLY:
        a, b = key.split('-')
        out[key] = {k:n-arms[b]['proofs'][k] for k,n in arms[a]['proofs'].items()}
    return out


def totals(runs):
    # Keep E29's exact aggregation rules, in particular no team average
    # when any scene is disconnected. Its mode diagnostic does not apply.
    def batch(arms):
        slots = dict(zip(prior.ARMS, arms, strict=True))
        renamed = [dict(row,modes={},arms={k:row['arms'][a] for k,a in slots.items()})
                   for row in runs]
        result = prior.totals(renamed)
        result['arms'] = {a:result['arms'][k] for k,a in slots.items()}
        return result
    result = batch(ARMS[:6])
    extra = batch('SXPGUW')
    del result['modes']
    result['arms'].update({a:extra['arms'][a] for a in ('S','X')})
    result['veto_effect'] = _veto_effect(result['arms'])
    return result


def evaluate(indoor, output):
    from landmark_replay30 import sources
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
            row = prior._negative(preds, frames, twins.negative_bounds(name, frames, receipt))
        row.update(seal=h, predictions=seal['hashes'], audit=seal['audit'],
                   veto_effect=_veto_effect(row['arms']))
        row['limit_bytes'] = prior.PER_VIEW*len(frames)*(len(row['keyframes'])-1)
        results[name] = row
        print(name, [(a,v['hits'],v['first']['wrong']) for a,v in row['arms'].items()], flush=True)
    return dict(results=results, code=code,
                cohorts={k:totals([results[n] for n in names]) for k,names in prior.GROUPS.items()},
                judge={n:digest(Path(__file__).with_name(n)) for n in
                       ('landmark_score30.py','memory_score29.py','indoor_evaluate28.py',
                        'indoor_score28.py','scene_score27.py','scene_maze27.py',
                        'challenge_twins.py','dense_twins.py')})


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
            raise ValueError('Different E30 scores')
    else:
        with args.out.open('x') as out:
            json.dump(report, out, sort_keys=True, indent=2, allow_nan=False)
            out.write('\n')

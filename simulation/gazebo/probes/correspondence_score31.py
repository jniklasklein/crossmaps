"""E31: validate all predictions first, then apply the original E30 judge.

One paired contrast per intervention. Never pool indoor teams, maze
trajectories and twin exclusion bounds. Uncapped policies are unchanged:
their sealed E30 records constrain eligibility but are not new outcomes.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from collab_evaluation import error
import correspondence_replay31 as replay
import landmark_score30 as old
import scene_score27 as prior
from scene_replay27 import digest


ARMS = ('CL','P','G','J','S','K')
CONTRASTS = ('G-J','S-K','P-J','J-K','CL-J')
GROUPS = dict(old.prior.GROUPS, maze=list(old.twins.MAZE))


def sealed(args, name, code):
    frames, meta, receipt, parent, controls = replay.load(args, name, False)
    path = args.out/name
    body = (path/'seal.json').read_bytes()
    seal = json.loads(body)
    if (name != seal['name'] or seal['code'] != code or parent != seal['parent']
            or seal['inputs'] != json.loads(json.dumps(receipt))
            or set(seal['hashes']) != set(replay.ARMS)):
        raise ValueError('Different source, recording or experiment: '+name)
    preds = {}
    for arm, expected in seal['hashes'].items():
        raw = (path/(arm+'.json')).read_bytes()
        if sha256(raw).hexdigest() != expected:
            raise ValueError('Prediction changed: '+name+'/'+arm)
        preds[arm] = json.loads(raw)
    for k in ('G','S'):
        if controls[k] != preds[k]:
            raise ValueError('Different control: '+k)
    # Check J/K in the respective G/S slots of the frozen judge, including
    # chronology, cache availability, exact charges, deferrals and proofs.
    old._validate(frames, dict(controls, G=preds['J'], S=preds['K']))
    replay.measurements(dict(controls, **preds))
    preds.update({k:controls[k] for k in ('CL','P')})
    for f in frames:
        for field in ('rgb','depth','surfaces','colors','points_camera'):
            f.pop(field,None)
    return frames, meta, receipt, preds, seal, sha256(body).hexdigest()


def changes(rows, hits):
    """Count both recovered and displaced query–peers, not raw fit gains."""
    out = {}
    for key in CONTRASTS:
        a, b = key.split('-')
        out[key] = dict(gained=len(hits[b]-hits[a]), lost=len(hits[a]-hits[b]),
                        both=len(hits[a]&hits[b]),
                        different=sum(t != u for (_,_,t),(_,_,u) in
                                      zip(rows[a]['queries'],rows[b]['queries'],strict=True)))
    return out


def proof_delta(before, after, classify):
    """Compare exposure identities: unchanged counts can hide a new bad proof."""
    def grades(pred):
        rows = pred['rows']
        out = {}
        for e in pred['proofs']:
            a, b = rows[e['earlier']], rows[e['now']]
            out[(*a[:2], *b[:2])] = prior.joint(classify(*a), classify(*b))
        return out
    a, b = grades(before), grades(after)
    return {f'{event}_{kind}':n for event, src, dst in (('added',b,a),('removed',a,b))
            for kind,n in prior.tally(src[k] for k in src.keys()-dst.keys()).items()}


def evaluate_scene(name, trial):
    frames, meta, receipt, preds, seal, h = trial
    data = {f['id']:f for f in frames}
    hits = {}
    if name in old.SCENES:
        gt = old.reference(name)
        slots = dict(zip('ABCDER',ARMS,strict=True))
        result = old.score_scene({k:preds[a] for k,a in slots.items()}, frames, meta, gt)
        result['arms'] = {a:result['arms'][k] for k,a in slots.items()}
        result['reference'] = {k:sha256(np.array(v,dtype='<f8').tobytes()).hexdigest()
                               for k,v in gt.items()}
        truth = {f['id']:gt[f['robot_id']][f['index']] for f in frames}
        for arm, row in result['arms'].items():
            bins, hits[arm] = old.prior._viewpoints(preds[arm], truth)
            if len(hits[arm]) != row['hits']:
                raise ValueError('Different viewpoints')
            row.update(viewpoints=bins, stats=preds[arm]['stats'])
    elif name in old.twins.CLIPS:
        bounds = old.twins.negative_bounds(name, frames, receipt)
        result = old.prior._negative(preds, frames, bounds)
    else:
        truth = old.twins.reference(name, frames, receipt)
        result = dict(arms={}, frames=len(frames),
                      truth=digest(old.twins.RUNTIME/name/'probe-keyframe-truth.json'))

    def classify(q,t,T):
        if name in old.twins.CLIPS:
            return old.twins.classify(bounds,q,t,T)
        return prior.outcome(error(T, np.linalg.inv(truth[t]) @ truth[q]),.10)

    if name in old.twins.MAZE:
        eligible = {q for (q,t),v in meta.items() if v['ok'] and
                    classify(q,t,v['T_target_source']) == 'correct'}
        result['opportunities'] = len(eligible)
        for arm,pred in preds.items():
            row, hits[arm] = prior.summary(pred,data,classify,truth)
            if not {q for q,_ in hits[arm]} <= eligible:
                raise ValueError('Improper eligible query')
            row.update(queries=len(pred['queries']), stats=pred['stats'],
                       wrong_links=int(row['proofs']['wrong']>0))
            result['arms'][arm] = row
    if hits:
        result['changes'] = changes(preds, hits)
    result['proof_delta'] = {}
    for key in ('G-J','S-K'):
        a,b = key.split('-')
        result['proof_delta'][key] = proof_delta(preds[a], preds[b], classify)
    result.update(seal=h, parent=seal['parent'], predictions=seal['hashes'], audit=seal['audit'])
    return result


def aggregate(rows, maze):
    summed = old.prior._sum_counts
    if not maze:
        slots = dict(zip(old.prior.ARMS,ARMS,strict=True))
        total = old.prior.totals([dict(r,modes={},arms={k:r['arms'][a] for k,a in slots.items()})
                                  for r in rows])
        total['arms'] = {a:total['arms'][k] for k,a in slots.items()}
        del total['modes']
    else:
        total = dict(arms={}, frames=sum(r['frames'] for r in rows),
                     opportunities=sum(r['opportunities'] for r in rows),
                     changes={k:summed(r['changes'][k] for r in rows) for k in CONTRASTS})
        for a in ARMS:
            samples = [r['arms'][a] for r in rows]
            t = {k:sum(r[k] for r in samples) for k in
                 ('hits','empty','queries','checks','bytes','good_links','wrong_links','context_tested')}
            t.update({k:summed(r[k] for r in samples) for k in
                      ('before','veto','kept','proofs','first','factors','stats','wire')})
            tr = [x['trajectory'] for x in samples]
            t['connected'] = sum(x is not None for x in tr)
            # E30 pools retained camera errors, not equal per-run means.
            t['rmse_m'] = (float(np.sqrt(sum(x['rmse_m']**2*x['n'] for x in tr) /
                                         sum(x['n'] for x in tr))) if all(tr) else None)
            total['arms'][a] = t
    total['proof_delta'] = {k:summed(r['proof_delta'][k] for r in rows) for k in ('G-J','S-K')}
    return total


def evaluate(args):
    old.check()
    code = replay.sources()
    trials = {name:sealed(args,name,code) for name in replay.NAMES}
    if replay.sources() != code:
        raise ValueError('Replay code changed while reading sealed trials')
    results = {name:evaluate_scene(name,t) for name,t in trials.items()}
    cohorts = {k:aggregate([results[n] for n in names],k=='maze') for k,names in GROUPS.items()}
    judge = {n:digest(Path(__file__).with_name(n)) for n in
             ('correspondence_score31.py','landmark_score30.py','memory_score29.py',
              'indoor_evaluate28.py','indoor_score28.py','scene_score27.py','scene_maze27.py',
              'challenge_twins.py','dense_twins.py')}
    return dict(code=code, judge=judge, results=results, cohorts=cohorts)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['score','check'])
    replay.arguments(cli)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    report = evaluate(args)
    path = args.out/'scores.json'
    if args.stage=='check':
        if report != json.loads(path.read_bytes()):
            raise ValueError('Different E31 scores')
    else:
        with path.open('x') as out:
            json.dump(report,out,sort_keys=True,allow_nan=False,indent=2)
            out.write('\n')
    for key,summary in report['cohorts'].items():
        print(key,[(k,r['hits'],r['proofs']['wrong'],r['bytes']) for k,r in summary['arms'].items()])

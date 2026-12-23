"""E33 judge: preflight all scenes and matched purchases before references.

J→I, O→N, K→Y and H→B change only the runner-up score. I→N and Y→B
contrast the hierarchy, where compressed-byte budgets can also differ.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from collab_evaluation import error
import consolidation_score32 as groups
import correspondence_score31 as prior
import independent_replay33 as replay
import landmark_score30 as old
import scene_score27 as judge
from scene_replay27 import digest


ARMS = tuple(replay.CONTROLS.values()) + replay.ARMS
SLOTS = dict(zip(old.ARMS,ARMS,strict=True))
MATCHED = tuple(b+'-'+a for a,b in replay.CONTROLS.items())
CONTRASTS = MATCHED + ('I-N','Y-B','J-N','K-B')
CONTROL = Path(__file__).parents[1]/'baselines/object-guided-consolidation-20261217/scores.json'


def validate(control, challenger, baseline, shadow):
    """Same hierarchy means identical paid prefix and same common fits."""
    if control['wire'] != challenger['wire'] or baseline != shadow:
        raise ValueError('Different purchases from matched control')
    common = {(f['q'],f['t']):f for f in control['fits']}
    for f in challenger['fits']:
        if common.get((f['q'],f['t']),f) != f:
            raise ValueError('Changed native fit, witness or veto on shared pair')


def sealed(args, name, code):
    cv2.setNumThreads(1)
    frames,meta,receipt,parent,controls,preds,_,baselines = replay.load(args,name,False)
    folder = args.out/name
    body = (folder/'seal.json').read_bytes()
    seal = json.loads(body)
    if (name != seal['name'] or seal['code'] != code or parent != seal['parent']
            or seal['inputs'] != json.loads(json.dumps(receipt))
            or set(seal['hashes']) != set(replay.ARMS)):
        raise ValueError('Different source, recording or experiment: '+name)
    read = replay.groups.read
    shadow = read(folder/'baselines.json',seal['baselines'])
    if set(shadow) != set(replay.PAIRS):
        raise ValueError('Wrong baseline inventory')
    preds.update({a:read(folder/(a+'.json'),h) for a,h in seal['hashes'].items()})
    for a,b in replay.PAIRS.items():
        c,d = replay.CONTROLS[a],replay.CONTROLS[b]
        # E32 checks the actual slot (including a blocked first choice),
        # cache completeness, schedule, budget, row, proof and deferral.
        groups.validate(frames,preds[c],preds[d],baselines[c],controls['U']['queries'])
        groups.validate(frames,preds[a],preds[b],shadow[a],controls['U']['queries'])
        validate(preds[c],preds[a],baselines[c],shadow[a])
        validate(preds[d],preds[b],baselines[c],shadow[a])
        baselines[a] = baselines[b] = shadow[a]
        baselines[d] = baselines[c]
    replay.prior.measurements({**controls, **preds})
    for f in frames:
        for field in ('rgb','depth','surfaces','colors','points_camera'):
            f.pop(field,None)
    return frames,meta,receipt,preds,seal,sha256(body).hexdigest(),baselines


def decisions(before, after, classify):
    """Matched changed decisions, indexed by the inspector's paid check.

    A paid runner-up is not necessarily preceded by a paid first choice.
    Grade both selected cameras and distinguish an already covered query.
    """
    def outcomes(pred):
        return {(f['q'],f['t']):('withheld' if f['context']['veto'] else
                                 classify(f['q'],f['t'],f['T'])) for f in pred['fits']}
    left,right = outcomes(before),outcomes(after)
    rows = []
    check = 0
    for (q,y,a),(r,z,b) in zip(before['queries'],after['queries'],strict=True):
        check += len(a)
        if (q,y) != (r,z) or len(a) != len(b) or a[:-1] != b[:-1]:
            raise ValueError('Different lane, prefix or paid slot count')
        if a == b:
            continue
        first = left.get((q,a[0]),'miss') if len(a)==2 else 'unpaid'
        src,dst = left.get((q,a[-1]),'miss'),right.get((q,b[-1]),'miss')
        effect = 'unchanged'
        if first != 'correct' and (src=='correct') != (dst=='correct'):
            effect = 'gained' if dst=='correct' else 'lost'
        rows.append(dict(check=check,first=first,before=src,after=dst,effect=effect))
    return rows


def evaluate_scene(name, trial):
    frames,meta,receipt,preds,seal,h,baselines = trial
    data = {f['id']:f for f in frames}
    if name in old.SCENES:
        gt = old.reference(name)
        result = old._indoor({k:preds[a] for k,a in SLOTS.items()},frames,meta,gt)
        result['arms'] = {a:result['arms'][k] for k,a in SLOTS.items()}
        truth = {f['id']:gt[f['robot_id']][f['index']] for f in frames}
    elif name in old.twins.CLIPS:
        bounds = old.twins.negative_bounds(name,frames,receipt)
        result = old.prior._negative(preds,frames,bounds)
    else:
        truth = old.twins.reference(name,frames,receipt)
        result = dict(arms={},frames=len(frames),
                      truth=digest(old.twins.RUNTIME/name/'probe-keyframe-truth.json'))

    def classify(q,t,T):
        if name in old.twins.CLIPS:
            return old.twins.classify(bounds,q,t,T)
        return judge.outcome(error(T, np.linalg.inv(truth[t]) @ truth[q]),.10)

    if name in old.twins.MAZE:
        eligible = {q for (q,t),v in meta.items() if v['ok'] and
                    classify(q,t,v['T_target_source']) == 'correct'}
        result['opportunities'] = len(eligible)
        for arm,pred in preds.items():
            row, hits = judge.summary(pred,data,classify,truth)
            if not {q for q,_ in hits} <= eligible:
                raise ValueError('Improper eligible query')
            row.update(queries=len(pred['queries']), stats=pred['stats'],
                       wrong_links=int(row['proofs']['wrong']>0))
            result['arms'][arm] = row
    hits = {a:{(q,data[t]['robot_id']) for q,t,T in pred['rows']
               if classify(q,t,T)=='correct'} for a,pred in preds.items()}
    if any(len(x)!=result['arms'][a]['hits'] for a,x in hits.items()):
        raise ValueError('Inconsistent coverage')
    result['changes'],result['proof_delta'],result['decisions'] = {},{},{}
    for key in CONTRASTS:
        a,b = key.split('-')
        changes = groups.changes(preds[a],preds[b],hits[a],hits[b])
        changes.update(groups.mechanisms(preds[a],preds[b],baselines[a],baselines[b],classify))
        result['changes'][key] = changes
        result['proof_delta'][key] = prior.proof_delta(preds[a],preds[b],classify)
        if key in MATCHED:
            rows = decisions(preds[a],preds[b],classify)
            if len(rows) != changes['different'] or any(
                    sum(r['effect']==k for r in rows) != changes[k] for k in ('gained','lost')):
                raise ValueError('Unexplained query change: '+name+'/'+key)
            result['decisions'][key] = rows
    result.update(seal=h,parent=seal['parent'],predictions=seal['hashes'],audit=seal['audit'],
                  baselines=seal['baselines'])
    return result


def aggregate(rows, maze):
    summed = old.prior._sum_counts
    if not maze:
        # Equal indoor scene weights, no partial team averages.
        total = old.totals([dict(r,arms={k:r['arms'][a] for k,a in SLOTS.items()}) for r in rows])
        total['arms'] = {a:total['arms'][k] for k,a in SLOTS.items()}
        del total['veto_effect']
    else:
        # Pool retained maze camera errors as in E27.
        total = dict(arms={},frames=sum(r['frames'] for r in rows),
                     opportunities=sum(r['opportunities'] for r in rows))
        for a in ARMS:
            samples = [r['arms'][a] for r in rows]
            t = {k:sum(r[k] for r in samples) for k in
                 ('hits','empty','queries','checks','bytes','good_links','wrong_links','context_tested')}
            t.update({k:summed(r[k] for r in samples) for k in
                      ('before','veto','kept','proofs','first','factors','stats','wire')})
            tr = [x['trajectory'] for x in samples]
            t['connected'] = sum(x is not None for x in tr)
            t['rmse_m'] = (float(np.sqrt(sum(x['rmse_m']**2*x['n'] for x in tr) /
                                         sum(x['n'] for x in tr))) if all(tr) else None)
            total['arms'][a] = t
    for field in ('proof_delta','changes'):
        total[field] = {key:summed(r[field][key] for r in rows) for key in CONTRASTS}
    return total


def evaluate(args):
    old.check()
    code = replay.sources()
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {name:pool.submit(sealed,args,name,code) for name in replay.NAMES}
        trials = {name:job.result() for name,job in jobs.items()}
    if replay.sources() != code:
        raise ValueError('Replay code changed during preflight')
    recorded = json.loads(CONTROL.read_bytes())
    for name,trial in trials.items():
        if trial[4]['parent'] != recorded['results'][name]['seal']:
            raise ValueError('Unregistered E32 control seal: '+name)
    results = {name:evaluate_scene(name,t) for name,t in trials.items()}
    cohorts = {k:aggregate([results[n] for n in names],k=='maze')
               for k,names in prior.GROUPS.items()}
    for key,rows in (('results',results),('cohorts',cohorts)):
        for name,row in rows.items():
            saved = recorded[key][name]
            if any(row['arms'][a] != saved['arms'][a] for a in replay.CONTROLS.values()):
                raise ValueError('Different E32 control scores: '+name)
    judge_files = {n:digest(Path(__file__).with_name(n)) for n in
                   ('independent_score33.py',*recorded['judge'])}
    if any(judge_files[n]!=v for n,v in recorded['judge'].items()):
        raise ValueError('Changed E32 judge')
    return dict(code=code,judge=judge_files,results=results,cohorts=cohorts,control=digest(CONTROL))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=['score','check'])
    replay.arguments(cli)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    report = evaluate(args)
    path = args.out/'scores.json'
    if args.stage=='check':
        if report != json.loads(path.read_bytes()):
            raise ValueError('Different E33 scores')
    else:
        with path.open('x') as out:
            json.dump(report,out,sort_keys=True,allow_nan=False,indent=2)
            out.write('\n')
    for key,summary in report['cohorts'].items():
        print(key,[(k,r['hits'],r['proofs']['wrong'],r['bytes']) for k,r in summary['arms'].items()])

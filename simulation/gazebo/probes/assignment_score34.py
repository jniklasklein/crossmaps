"""E34 judge: preflight all seals and paid prefixes before using references."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from collab_evaluation import error
import assignment_replay34 as replay
import consolidation_score32 as groups
import correspondence_score31 as prior
import independent_score33 as greedy
import landmark_score30 as old
import scene_score27 as judge
from scene_replay27 import digest


ARMS = tuple(replay.METHODS) + tuple(replay.METHODS.values())
MATCHED = tuple(a+'-'+b for block in (replay.METHODS,replay.METHODS.values())
                for a,b in combinations(block,2))
CONTRASTS = MATCHED + tuple(a+'-'+b for a,b in replay.METHODS.items())
CONTROL = Path(__file__).parents[1]/'baselines/object-guided-independent-20261217/scores.json'


def sealed(args, name, code):
    cv2.setNumThreads(1)
    frames,meta,receipt,parent,controls,_,shadow,hashes,preds = replay.load(args,name,False)
    folder = args.out/name
    body = (folder/'seal.json').read_bytes()
    seal = json.loads(body)
    if (name != seal['name'] or seal['code'] != code or parent != seal['parent']
            or seal['inputs'] != json.loads(json.dumps(receipt)) or seal['controls'] != hashes
            or set(seal['hashes']) != set(replay.ARMS)):
        raise ValueError('Different source, control or recording: '+name)
    read = replay.groups.read
    baselines = read(folder/'baselines.json',seal['baselines'])
    if baselines != dict.fromkeys(replay.PAIRS,shadow):
        raise ValueError('Different cache shadow: '+name)
    preds.update({a:read(folder/(a+'.json'),h) for a,h in seal['hashes'].items()})
    for a,b in replay.METHODS.items():
        groups.validate(frames,preds[a],preds[b],shadow,controls['U']['queries'])
    for key in MATCHED:
        # Also compare HG and GC directly; they may share a new fit not in N.
        a,b = key.split('-')
        greedy.validate(preds[a],preds[b],shadow,shadow)
    replay.prior.measurements({**controls, **preds})
    for f in frames:
        for field in ('rgb','depth','surfaces','colors','points_camera'):
            f.pop(field,None)
    return frames,meta,receipt,preds,seal,sha256(body).hexdigest(),shadow


def paired(preds, hits, shadow, classify):
    changes, proofs, decisions = {}, {}, {}
    for key in CONTRASTS:
        a,b = key.split('-')
        before,after = preds[a],preds[b]
        delta = groups.changes(before,after,hits[a],hits[b])
        delta.update(groups.mechanisms(before,after,shadow,shadow,classify))
        # Keys are ordered four-camera tuples, not indices in vetoed tables.
        proofs[key] = prior.proof_delta(before,after,classify)
        changes[key] = delta
        if key in MATCHED:
            rows = greedy.decisions(before,after,classify)
            if len(rows) != delta['different'] or any(
                    sum(r['effect']==k for r in rows) != delta[k] for k in ('gained','lost')):
                raise ValueError('Unexplained query change: '+key)
            decisions[key] = rows
        elif delta['different'] or delta['gained'] or proofs[key]['added_wrong']:
            raise ValueError('Deferral introduced a request, hit or wrong proof')
    return dict(changes=changes,proof_delta=proofs,decisions=decisions)


def evaluate_scene(name, trial):
    frames,meta,receipt,preds,seal,h,shadow = trial
    data = {f['id']:f for f in frames}
    if name in old.SCENES:
        gt = old.reference(name)
        slots = dict(zip('ABCDER',ARMS,strict=True))
        result = old.score_scene({k:preds[a] for k,a in slots.items()},frames,meta,gt)
        result['arms'] = {a:result['arms'][k] for k,a in slots.items()}
        result['reference'] = {k:sha256(np.array(v,dtype='<f8').tobytes()).hexdigest()
                               for k,v in gt.items()}
        truth = {f['id']:gt[f['robot_id']][f['index']] for f in frames}
        for a,row in result['arms'].items():
            bins,seen = old.prior._viewpoints(preds[a],truth)
            if len(seen) != row['hits']:
                raise ValueError('Different viewpoints')
            row.update(viewpoints=bins,stats=preds[a]['stats'])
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
        for a,pred in preds.items():
            row,seen = judge.summary(pred,data,classify,truth)
            if not {q for q,_ in seen} <= eligible:
                raise ValueError('Improper eligible query')
            row.update(queries=len(pred['queries']), stats=pred['stats'],
                       wrong_links=int(row['proofs']['wrong']>0))
            result['arms'][a] = row
    hits = {a:{(q,data[t]['robot_id']) for q,t,T in pred['rows']
               if classify(q,t,T)=='correct'} for a,pred in preds.items()}
    if any(len(s)!=result['arms'][a]['hits'] for a,s in hits.items()):
        raise ValueError('Inconsistent coverage')
    result.update(paired(preds,hits,shadow,classify))
    result.update(seal=h,parent=seal['parent'],predictions=seal['hashes'],audit=seal['audit'],
                  controls=seal['controls'],baselines=seal['baselines'])
    return result


def aggregate(rows, maze):
    summed = old.prior._sum_counts
    if not maze:
        # E29 averages indoor trajectories only over complete teams.
        slots = dict(zip(old.prior.ARMS,ARMS,strict=True))
        total = old.prior.totals([dict(r,modes={},arms={k:r['arms'][a] for k,a in slots.items()})
                                  for r in rows])
        total['arms'] = {a:total['arms'][k] for k,a in slots.items()}
        del total['modes']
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
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = {name:pool.submit(sealed,args,name,code) for name in replay.NAMES}
        trials = {name:job.result() for name,job in jobs.items()}
    if replay.sources() != code:
        raise ValueError('Replay code changed during preflight')
    recorded = json.loads(CONTROL.read_bytes())
    for name,trial in trials.items():
        if trial[4]['parent'] != recorded['results'][name]['seal']:
            raise ValueError('Unregistered E33 control seal: '+name)
    judge_files = {n:digest(Path(__file__).with_name(n)) for n in
                   ('assignment_score34.py',*recorded['judge'])}
    if any(judge_files[n]!=v for n,v in recorded['judge'].items()):
        raise ValueError('Changed E33 judge')
    results = {name:evaluate_scene(name,t) for name,t in trials.items()}
    cohorts = {k:aggregate([results[n] for n in names],k=='maze')
               for k,names in prior.GROUPS.items()}
    for key,rows in (('results',results),('cohorts',cohorts)):
        for name,row in rows.items():
            saved = recorded[key][name]
            if any(row['arms'][a] != saved['arms'][a] for a in replay.CONTROLS):
                raise ValueError('Different E33 control scores: '+name)
            for field in ('reference','truth'):
                if row.get(field) != saved.get(field):
                    raise ValueError('Different E33 reference: '+name)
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
            raise ValueError('Different E34 scores')
    else:
        with path.open('x') as out:
            json.dump(report,out,sort_keys=True,allow_nan=False,indent=2)
            out.write('\n')
    for key,summary in report['cohorts'].items():
        print(key,[(k,r['hits'],r['proofs']['wrong'],r['bytes']) for k,r in summary['arms'].items()])

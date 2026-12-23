"""E32 judge. Seal every scene before evaluating any reference observation.

J/K are E31. D/T, F/L, O/H differ only by capture-local grouping. Each
pair shares its purchases. Between pairs compare both query and camera IDs;
a few compressed bytes can change which checks are affordable.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from collab_evaluation import error
import consolidation_replay32 as replay
import correspondence_score31 as prior
import landmark_score30 as old
import scene_score27 as judge
from scene_replay27 import digest

# Map each independent arm to one evaluation slot. Never use E30 contrasts.
SLOTS = dict(zip(old.ARMS, replay.ARMS, strict=True))
CONTRASTS = ('J-D','J-F','J-O','D-F','F-O','K-T','K-L','K-H','T-L','L-H')


def validate(frames, primary, deferred, baseline, first):
    # E30 checks every release, native fit, proof, charge, budget, row and
    # deferral. Pad its unused slots with the same arm. Check the different
    # compressed packet schedules independently, never assume equal invoices.
    policies = dict.fromkeys(old.ARMS,primary)
    policies.update(S=deferred,X=deferred)
    old._validate(frames,policies)
    # Check the paid camera trace against the actual no-layout runner-up
    # and the original UNcapped first camera; a single paid target can
    # be a runner-up if the anchor was too expensive.
    owner = {f['id']:f['robot_id'] for f in frames}
    complete = {}
    fits = {(f['q'],f['t']) for f in primary['fits']}
    swapped = 0
    for row, control, unrestricted in zip(primary['queries'],baseline,first,strict=True):
        q, peer, paid = row
        candidates = control[2]
        if (row[:2] != control[:2] or row[:2] != unrestricted[:2]
                or len(paid) != len(candidates)):
            raise ValueError('Different baseline, schedule or paid slot count')
        cache = complete.setdefault((owner[q],peer),set())
        if paid != candidates:
            first_target = unrestricted[2][:1]
            if (not first_target or paid[:-1] != candidates[:-1] or
                    first_target[0] in (paid[-1],candidates[-1]) or
                    not {paid[-1],candidates[-1]} <= cache):
                raise ValueError('Changed first slot or incomplete cache')
            swapped += 1
        cache.update(t for t in paid if (q,t) in fits)
    if swapped != primary['stats'].get('swaps',0):
        raise ValueError('Different swaps')


def sealed(args, name, code):
    cv2.setNumThreads(1)
    frames, meta, receipt, parent, controls, original = replay.load(args,name,False)
    folder = args.out/name
    body = (folder/'seal.json').read_bytes()
    seal = json.loads(body)
    if (name != seal['name'] or seal['code'] != code or parent != seal['parent']
            or seal['inputs'] != json.loads(json.dumps(receipt))
            or set(seal['hashes']) != set(replay.ARMS)):
        raise ValueError('Different source, recording or experiment: '+name)
    if set(replay.read(folder/'trees.json',seal['trees'])) != {f['id'] for f in frames}:
        raise ValueError('Wrong tree inventory')
    baselines = replay.read(folder/'baselines.json',seal['baselines'])
    if set(baselines) != set(replay.PAIRS) or baselines['J'] != controls['CL']['queries']:
        raise ValueError('Wrong baseline inventory')
    preds = {a:replay.read(folder/(a+'.json'),h) for a,h in seal['hashes'].items()}
    if any(preds[a]!=p for a,p in original.items()):
        raise ValueError('Different E31 control')
    for a,b in replay.PAIRS.items():
        validate(frames,preds[a],preds[b],baselines[a],controls['U']['queries'])
    replay.prior.measurements({**controls, **preds})
    for f in frames:
        for field in ('rgb','depth','surfaces','colors','points_camera'):
            f.pop(field,None)
    return frames, meta, receipt, preds, seal, sha256(body).hexdigest(), baselines


def changes(before,after,hits_a,hits_b):
    """Distinguish different cache purchases from different layout selections."""
    return dict(gained=len(hits_b-hits_a), lost=len(hits_a-hits_b),
                both=len(hits_a&hits_b),
                different=sum(t != u for (_,_,t),(_,_,u) in
                              zip(before['queries'],after['queries'],strict=True)),
                changed_count=sum(len(t)!=len(u) for (_,_,t),(_,_,u) in
                                  zip(before['queries'],after['queries'],strict=True)))


def mechanisms(before, after, baseline_a, baseline_b, classify):
    """Separate changes from the packet budget, ranking and common-fit veto.

    A different no-layout purchase already changes the choice set. Do not
    attribute that request to ranking. The reverse implication need not
    hold: earlier cache differences can also influence later placements.
    """
    count = dict(cache_changes=0,different_same_cache_choice=0)
    for pre,post,ca,cb in zip(before['queries'],after['queries'],baseline_a,baseline_b,strict=True):
        if not pre[:2] == post[:2] == ca[:2] == cb[:2]:
            raise ValueError('Different opportunity order')
        count['cache_changes'] += ca != cb
        count['different_same_cache_choice'] += ca == cb and pre != post
    def votes(pred):
        return {(f['q'],f['t']):f for f in pred['fits']}
    left,right = votes(before),votes(after)
    common = left.keys() & right.keys()
    for label, src, dst in (('released',left,right), ('withheld',right,left)):
        grades = judge.tally(classify(*key,src[key]['T']) for key in common
                             if src[key]['context']['veto'] and not dst[key]['context']['veto'])
        count.update({label+'_'+k:v for k,v in grades.items()})
    return count


def evaluate_scene(name, trial):
    frames, meta, receipt, preds, seal, h, baselines = trial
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
    result['changes'],result['proof_delta'] = {},{}
    shadow = dict(baselines,**{b:baselines[a] for a,b in replay.PAIRS.items()})
    for key in CONTRASTS:
        a,b = key.split('-')
        result['changes'][key] = changes(preds[a],preds[b],hits[a],hits[b])
        result['changes'][key].update(mechanisms(preds[a],preds[b],shadow[a],shadow[b],classify))
        result['proof_delta'][key] = prior.proof_delta(preds[a],preds[b],classify)
    result.update(seal=h, parent=seal['parent'], predictions=seal['hashes'], audit=seal['audit'],
                  trees=seal['trees'],baselines=seal['baselines'])
    return result


def aggregate(rows,maze):
    summed = old.prior._sum_counts
    if not maze:
        # Keep equal weights per scene and refuse partial team averages.
        total = old.totals([dict(r,arms={k:r['arms'][a] for k,a in SLOTS.items()}) for r in rows])
        total['arms'] = {a:total['arms'][k] for k,a in SLOTS.items()}
        del total['veto_effect']
    else:
        # E27 pools retained camera errors, not equal per-run means.
        total = dict(arms={},frames=sum(r['frames'] for r in rows),
                     opportunities=sum(r['opportunities'] for r in rows))
        for a in replay.ARMS:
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
    # The twin loader runs its own four-thread native verifier. Keep its
    # OpenCV settings and temporary image buffers in isolated processes.
    with ProcessPoolExecutor(max_workers=2) as pool:
        jobs = {name:pool.submit(sealed,args,name,code) for name in replay.NAMES}
        trials = {name:job.result() for name,job in jobs.items()}
    if replay.sources()!=code:
        raise ValueError('Changed replay during preflight')
    results = {name:evaluate_scene(name,t) for name,t in trials.items()}
    cohorts = {k:aggregate([results[n] for n in names],k=='maze')
               for k,names in prior.GROUPS.items()}
    # Validate that the sealed controls still score identically, including
    # proof, factor, viewpoint, trajectory and byte counts in every scene.
    baseline = Path(__file__).parents[1]/'baselines/object-guided-correspondence-20261217/scores.json'
    recorded = json.loads(baseline.read_bytes())
    for key,rows in (('results',results),('cohorts',cohorts)):
        for name,row in rows.items():
            saved = recorded[key][name]
            if any(row['arms'][a] != saved['arms'][a] for a in ('J','K')):
                raise ValueError('Different E31 control scores: '+name)
            if key=='results' and saved['seal']!=row['parent']:
                raise ValueError('Unregistered E31 control seal: '+name)
    judge_files = {n:digest(Path(__file__).with_name(n)) for n in
                   ('consolidation_score32.py','correspondence_score31.py','landmark_score30.py',
                    'memory_score29.py','indoor_evaluate28.py','indoor_score28.py',
                    'scene_score27.py','scene_maze27.py','challenge_twins.py','dense_twins.py')}
    return dict(code=code,judge=judge_files,results=results,cohorts=cohorts,control=digest(baseline))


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
            raise ValueError('Different E32 scores')
    else:
        with path.open('x') as out:
            json.dump(report,out,sort_keys=True,allow_nan=False,indent=2)
            out.write('\n')
    for key,summary in report['cohorts'].items():
        print(key,[(k,r['hits'],r['proofs']['wrong'],r['bytes']) for k,r in summary['arms'].items()])

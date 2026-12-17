"""Supplemental E30 positive controls: the five E27 Gazebo maze sequences.

Run predict, score, check as separate processes. Require existing E27 native
grids; no new pair bank, labels, or E27 search decisions enter prediction.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import cv2
import numpy as np

import landmark_replay30 as replay
import scene_maze27 as maze
from scene_replay27 import digest, dump


def sources():
    return {**replay.sources(), Path(__file__).name:digest(Path(__file__))}


def load(root, name):
    bank = root/'bank'
    if not (bank/(name+'.jsonl')).is_file():
        raise FileNotFoundError('Require original E27 grid: '+name)
    frames, grid, receipt = maze.load(name, bank)
    old = json.loads((root/name/'seal.json').read_bytes())
    if (json.loads(json.dumps(receipt)) != old['inputs'] or receipt['matcher'] != replay.pipe.VERIFY
            or old['adapter'] != digest(Path(maze.__file__))):
        raise ValueError('Different E27 inputs or adapter')
    return frames, grid, receipt


def predict(root, out, name):
    code = sources()
    frames, grid, receipt = load(root, name)
    # Evidence.verify consults this deterministic function only after a
    # purchase, samples native recomputations and charges context on success.
    memo = {k:(v['T_target_source'].tolist() if v['ok'] else None) for k,v in grid.items()}
    with ThreadPoolExecutor(max_workers=3) as pool:
        service = replay.Service(frames, memo, pool)
        records = replay.schedule(frames, service, pool)
    if service.audit['new'] or sources() != code:
        raise ValueError('Unbound camera pair or changed replay')
    path = out/name
    path.mkdir(exist_ok=False)
    hashes = {}
    for arm,record in records.items():
        dest = path/(arm+'.json')
        dump(dest, record.result(frames))
        hashes[arm] = digest(dest)
    dump(path/'seal.json',dict(name=name,inputs=receipt,code=code,hashes=hashes,
                               audit=dict(service.audit,pairs=len(service.fits))))
    print('sealed', name, len(frames), len(service.fits), flush=True)


def evaluate(root, out):
    from collab_evaluation import error
    import landmark_score30 as judge
    import scene_score27 as prior
    code = sources()
    trials = {}
    for name in maze.MAZE:
        seal, receipt_hash, preds = judge._read(out/name, code)
        frames, grid, receipt = load(root,name)
        if seal['inputs'] != json.loads(json.dumps(receipt)):
            raise ValueError('Different observations or receipt')
        judge._validate(frames,preds)
        keys = ('id','stamp_ns','arrival_s','robot_id','source_id','feature_space_id','T_local_camera')
        views = [{k:f[k] for k in keys} for f in frames]
        trials[name] = views, grid, receipt, preds, seal, receipt_hash
        del frames
    if sources() != code:
        raise ValueError('Replay changed during preflight')
    runs = {}
    for name,(views,grid,receipt,preds,seal,h) in trials.items():
        gt = maze.reference(name,views,receipt)
        data = {f['id']:f for f in views}
        def classify(q,t,T):
            return prior.outcome(error(T, np.linalg.inv(gt[t]) @ gt[q]),.10)
        eligible = {q for (q,t),v in grid.items() if v['ok'] and
                    classify(q,t,v['T_target_source']) == 'correct'}
        arms, hits = {}, {}
        for a,pred in preds.items():
            row, hits[a] = prior.summary(pred,data,classify,gt)
            if not {q for q,_ in hits[a]} <= eligible:
                raise ValueError('Improper eligible query')
            row.update(queries=len(pred['queries']), stats=pred['stats'],
                       wrong_links=int(row['proofs']['wrong']>0))
            arms[a] = row
        changes = {}
        for key in judge.CONTRASTS:
            a,b = key.split('-')
            changes[key] = dict(gained=len(hits[b]-hits[a]),lost=len(hits[a]-hits[b]),
                                both=len(hits[a]&hits[b]))
        runs[name] = dict(seal=h,predictions=seal['hashes'],audit=seal['audit'],
                          frames=len(views),opportunities=len(eligible),arms=arms,
                          truth=digest(maze.RUNTIME/name/'probe-keyframe-truth.json'),
                          changes=changes,veto_effect=judge._veto_effect(arms))
    summed = judge.prior._sum_counts
    totals = dict(arms={},changes={k:summed(r['changes'][k] for r in runs.values())
                                   for k in judge.CONTRASTS})
    for k in ('frames','opportunities'):
        totals[k] = sum(r[k] for r in runs.values())
    for arm in replay.ARMS:
        rows = [r['arms'][arm] for r in runs.values()]
        t = {k:sum(r[k] for r in rows) for k in
             ('hits','empty','queries','checks','bytes','good_links','wrong_links','context_tested')}
        t.update({k:summed(r[k] for r in rows) for k in
                  ('before','veto','kept','proofs','first','factors','stats','wire')})
        tr = [x['trajectory'] for x in rows]
        t['connected'] = sum(x is not None for x in tr)
        # E27 pools retained camera errors, not equal per-run means or
        # the complete-frame indoor trajectory error. Do not drop failures.
        t['rmse_m'] = (float(np.sqrt(sum(x['rmse_m']**2*x['n'] for x in tr) /
                                    sum(x['n'] for x in tr))) if all(tr) else None)
        totals['arms'][arm] = t
        print(arm,t['hits'],t['good_links'],t['wrong_links'],t['rmse_m'],t['bytes'],flush=True)
    totals['veto_effect'] = judge._veto_effect(totals['arms'])
    return dict(code=code,results=runs,cohorts=dict(maze=totals),
                judge={m.__name__:digest(Path(m.__file__)) for m in (prior,judge,judge.prior)})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['predict','score','check'])
    cli.add_argument('root',type=Path)
    cli.add_argument('out',type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    if args.stage == 'predict':
        for name in maze.MAZE:
            predict(args.root,args.out,name)
    else:
        result = evaluate(args.root,args.out)
        path = args.out/'maze.json'
        if args.stage == 'check':
            if result != json.loads(path.read_bytes()):
                raise ValueError('Different maze scores')
        else:
            with path.open('x') as out:
                json.dump(result,out,allow_nan=False,sort_keys=True,indent=2)
                out.write('\n')

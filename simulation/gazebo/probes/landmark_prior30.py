"""E30 exploratory follow-up: a weak view can extend but never start a link.

Replay the sealed S and X fits in order. Never consult fitted map trajectories.
Two distinct earlier strong observations must already form an accepted proof.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

from scene_backend27 import solve
from scene_replay27 import digest, dump
import landmark_replay30 as replay
import landmark_score30 as judge
import landmark_maze30 as maze

PAIRS = {'R':'S','Y':'X'}


def compatible(candidate, proof):
    relative = np.linalg.inv(candidate) @ proof
    return (np.linalg.norm(relative[:3,3]) <= .075 and
            np.trace(relative[:3,:3]) >= 1 + 2*np.cos(np.deg2rad(3)))


def allowances(data, strict):
    """Stream proof events at their second observation; exclude same clock."""
    active = defaultdict(list)
    events = iter(strict['proofs'])
    event = next(events,None)
    rows = strict['rows']
    def clock(i):
        return data[rows[i][0]]['arrival_s']
    def transform(q,t,T):
        return data[t]['T_local_camera'] @ T @ np.linalg.inv(data[q]['T_local_camera'])
    for row in strict['fits']:
        q,t = row['q'],row['t']
        context = row['context']
        if not context['deferred'] or context['witness']['reason'] != 'planar_only':
            continue
        while event is not None and clock(event['now']) < data[q]['arrival_s']:
            u,v,B = rows[event['now']]
            a,b,A = rows[event['earlier']]
            lane = data[u]['robot_id'],data[v]['robot_id']
            active[lane].append(((a,b),(u,v),transform(a,b,A),transform(u,v,B)))
            event = next(events,None)
        current = data[t]['T_local_camera'] @ row['T']
        lane = data[q]['robot_id'],data[t]['robot_id']
        for left,right,A,B in reversed(active[lane]):
            if t not in (left[1],right[1]) and all(
                    compatible(current,M @ data[q]['T_local_camera']) for M in (A,B)):
                yield q,t,left,right
                break


def recover(data, strict):
    restored = {(q,t):(left,right) for q,t,left,right in allowances(data,strict)}
    fits = []
    for row in strict['fits']:
        proof = restored.get((row['q'],row['t']))
        if proof:
            row = dict(row,context=dict(row['context'],veto=False,deferred=False,
                                        prior_proof=proof))
        fits.append(row)
    rows = [(f['q'],f['t'],f['T']) for f in fits if not f['context']['veto']]
    stats = dict(strict['stats'],restored=len(restored),
                 deferred=strict['stats'].get('deferred',0)-len(restored))
    return dict(strict, fits=fits, rows=rows,stats=stats,**solve(list(data.values()), rows))


def load(args,name,images):
    if name in maze.maze.MAZE:
        frames,meta,receipt = maze.load(args.drives,name)
        base,code = args.maze_run,maze.sources()
    else:
        if name in judge.SCENES:
            frames,meta,receipt = judge.stream(args.indoor/name,images=images)
        else:
            frames,meta,receipt = judge.twins.load(name,None)
        base,code = args.indoor_run,replay.sources()
    seal,h,preds = judge._read(base/name,code)
    if seal['inputs'] != json.loads(json.dumps(receipt)):
        raise ValueError('Different source')
    judge._validate(frames,preds)
    data = {f['id']:f for f in frames}
    # Reuse S and X slots in the judge. Never modify the original seal.
    folder = args.out/name
    if images:
        folder.mkdir(exist_ok=False)
        for label,arm in PAIRS.items():
            dump(folder/(label+'.json'), recover(data,preds[arm]))
        dump(folder/'seal.json',dict(parent=h,source=digest(Path(__file__)),
                                     hashes={k:digest(folder/(k+'.json')) for k in PAIRS}))
        print('sealed', name, flush=True)
        return
    archive = json.loads((folder/'seal.json').read_bytes())
    if archive['parent']!=h or archive['source']!=digest(Path(__file__)):
        raise ValueError('Changed prediction source')
    for label,arm in PAIRS.items():
        path = folder/(label+'.json')
        if digest(path) != archive['hashes'][label]:
            raise ValueError('Changed output')
        preds[arm] = json.loads(path.read_bytes())
    judge._validate(frames,preds)
    for f in frames:
        for field in ('rgb','depth','surfaces','colors','points_camera'):
            f.pop(field,None)
    return data,meta,receipt,preds,archive


def evaluate(args,names):
    from scene_score27 import summary
    from collab_evaluation import error
    ready = {k:load(args,k,False) for k in names}
    result = {}
    for name,(data,meta,receipt,preds,archive) in ready.items():
        frames = list(data.values())
        if name in judge.SCENES:
            gt = judge.reference(name)
            scores = judge._indoor(preds,frames,meta,gt)
        elif name in maze.maze.MAZE:
            gt = maze.maze.reference(name,frames,receipt)
            scores = {'arms':{}}
            def classify(q,t,T):
                return judge.prior.outcome(error(T,np.linalg.inv(gt[t]) @ gt[q]),.10)
            for a in PAIRS.values():
                row,_ = summary(preds[a],data,classify,gt)
                row.update(stats=preds[a]['stats'])
                scores['arms'][a] = row
        else:
            bounds = judge.twins.negative_bounds(name,frames,receipt)
            scores = judge.prior._negative(preds,frames,bounds)
        result[name] = dict(seal=archive,arms={k:scores['arms'][a] for k,a in PAIRS.items()})
    return result


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['predict','score','check'])
    for item in ('indoor','indoor_run','drives','maze_run','out'):
        cli.add_argument(item,type=Path)
    args = cli.parse_args()
    cv2.setNumThreads(1)
    names = (*judge.SCENES,*maze.maze.MAZE,*judge.twins.CLIPS)
    if args.stage=='predict':
        for name in names:
            load(args,name,True)
    else:
        report = evaluate(args,names)
        dest = args.out/'prior.json'
        if args.stage=='score':
            with dest.open('x') as out:
                json.dump(report,out,sort_keys=True,allow_nan=False,indent=2)
                out.write('\n')
        elif json.loads(dest.read_bytes()) != report:
            raise ValueError('Different follow-up scores')

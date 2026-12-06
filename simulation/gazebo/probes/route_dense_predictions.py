"""Select a bounded, deterministic crop list from *predictions* (not eval labels).

By default encode a witness per confirmed endpoint: a cheap routing layer
after the geometry has established a correspondence.
"""
import argparse
from collections import Counter,defaultdict
from copy import deepcopy
import json
from pathlib import Path
import numpy as np
from replay_dense_observations import DEFAULT_CACHE
from replay_dense_semantics import OUT,Semantics,run


def requests(predictions, run_id, budget=512):
    if predictions['run_id']!=run_id or not 0<budget<=4096:
        raise ValueError('Invalid prediction run or encoding budget')
    selected=defaultdict(set); n=0
    for edge in sorted(predictions['predictions'],key=lambda x:(-float(x['score']),x['id'])):
        if edge['state']!='confirmed':continue
        for member in edge['members']:
            w=member['witnesses'][0];key=w['frame_id'];i=int(w['obs_id'])
            if i not in selected[key] and n<budget:
                selected[key].add(i);n+=1
    return {k:sorted(v) for k,v in selected.items()}


def route(predictions, read_scores):
    """Weak semantic negative changes object routing only, preserving measurements."""
    out=deepcopy(predictions); n=0
    for edge in out['predictions']:
        if edge['state']!='confirmed':continue
        witnesses=[m['witnesses'][0] for m in edge['members']]
        margins=[read_scores(w['frame_id'])[int(w['obs_id'])] for w in witnesses]
        known=len(margins)==2 and np.isfinite(margins).all()
        edge['geometry_state']='confirmed'
        edge['clip_routing']={'policy':'direct_mean_below_minus_0.05','witnesses':witnesses,
                              'mean_margin':float(np.mean(margins)) if known else None}
        if known and np.mean(margins)<-.05:
            edge['state']='provisional'
            edge['clip_routing']['reason']='structure_like_appearance'
            n+=1
    out['stats']['clip_routing_demotions']=n
    out['stats']['states']=dict(Counter(e['state'] for e in out['predictions']))
    return out


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('predictions',type=Path)
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE);p.add_argument('--out',type=Path,default=OUT)
    p.add_argument('--device',choices=['cpu','mps'],default='cpu');p.add_argument('--budget',type=int,default=512)
    p.add_argument('--prediction-output',type=Path,help='Write separate routed predictions, refusing overwrite')
    args=p.parse_args()
    import cv2,torch
    torch.set_num_threads(3);cv2.setNumThreads(1)
    pred=json.loads(args.predictions.read_bytes())
    req=requests(pred,args.run.name,args.budget)
    print(sum(map(len,req.values())),'representative direct crops',flush=True)
    run(args.run,args.cache,args.out,Semantics(args.device),req)
    if args.prediction_output:
        scores={}
        for fid in req:
            with np.load(args.out/args.run.name/f'{fid}.npz',allow_pickle=False) as z:
                scores[fid]=z['direct']
        # Default budget covers at most 256 links. Uncomputed crops remain unknown.
        def read(fid):
            if fid not in scores:
                with np.load(args.out/args.run.name/f'{fid}.npz',allow_pickle=False) as z:
                    scores[fid]=z['direct']
            return scores[fid]
        result=route(pred,read)
        with args.prediction_output.open('x') as f:json.dump(result,f,allow_nan=False)
        print('Demoted to provisional:',result['stats']['clip_routing_demotions'],flush=True)

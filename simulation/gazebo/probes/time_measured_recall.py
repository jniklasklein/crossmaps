"""Interleaved source-identity CPU comparison; excludes I/O, neural inference and drawing."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from replay_contrast_witness import ContrastWitnesses, clip_order


def paired(clip,stock,reverse_first=False):
    sm=json.loads((stock/'record.json').read_bytes())
    digest=hashlib.sha256((clip/'manifest.json').read_bytes()).hexdigest()
    if sm['manifest_sha256'] != digest:raise ValueError('Different source clip')
    timing=[[],[]]; tracks={}; seen={}
    for i,(stamp,r,p) in enumerate(clip_order(json.loads((clip/'manifest.json').read_bytes()))):
        if hashlib.sha256((clip/p).read_bytes()).hexdigest()!=sm['input_sha256'][i]:raise ValueError('Input changed')
        with (np.load(clip/p, allow_pickle=False) as sensor,
              np.load(stock/'control/shared_inputs'/p, allow_pickle=False) as f):
            meta=json.loads(f['metadata'].item())
            session=(r,meta['session_id'])
            if session not in tracks:
                tracks[session]=[ContrastWitnesses(measured_recall=v) for v in (False,True)]
            models=tracks[session]
            if not meta['integration_allowed']:
                for bank in models:bank.reset_continuity()
                continue
            kw=dict(depth=sensor['depth'],K=f['K'],pose=f['T_local_camera'],stamp=stamp,calibration=meta['calibration_id'])
        with (np.load(stock/'control/proposals'/p, allow_pickle=False) as d,
              np.load(stock/'features'/p, allow_pickle=False) as feat):
            if int(d['stamp_ns'])!=stamp or int(feat['stamp_ns'])!=stamp:raise ValueError('Cache stamp mismatch')
            kw.update(step=int(d['step']),masks=np.unpackbits(d['bits'],axis=-1,count=int(d['width'])).astype(bool),
                      dense=dict(features=feat['tokens'],meta=json.loads(str(feat['meta']))))
        # Alternate *within each robot*, not just the globally interleaved tape:
        # otherwise rover A always gets cold caches in one treatment.
        n=seen.get(session,0)
        seen[session]=n+1
        treatment_first=(n%2==1) ^ (r=='rover_b') ^ reverse_first
        for arm in ((1,0) if treatment_first else (0,1)):
            start=time.process_time_ns()
            models[arm].observe(**kw)
            timing[arm].append((time.process_time_ns()-start)/1e6)
    a,b=np.array(timing)
    stats=lambda x: dict(mean=float(np.mean(x)),p50=float(np.median(x)),p95=float(np.percentile(x,95)))
    return dict(manifest_sha256=digest,frames=len(a),reverse_first=reverse_first,scope='same-capture interleaved process CPU ms, contrast/recall kernel only',
                contrast=stats(a),measured_recall=stats(b),paired_delta=stats(b-a))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('clip','frozen_stock','output'):p.add_argument(arg,type=Path)
    p.add_argument('--reverse-first',action='store_true')
    args=p.parse_args()
    result=paired(args.clip,args.frozen_stock,args.reverse_first)
    with args.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False)

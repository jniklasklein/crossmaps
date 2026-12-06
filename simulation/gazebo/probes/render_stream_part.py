"""Show the actual measured patch in both independent witness pairs, not a live shared object."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from replay_dense_observations import STRIDE
from replay_part_links import load_inputs
from stream_measured_parts import Local,sparse_measured


def tile(f,mask):
    image=f['rgb']; h,w=image.shape[:2]
    y,x=np.divmod(mask,image[::STRIDE,::STRIDE].shape[1]);x=x*STRIDE;y=y*STRIDE
    if not len(x) or np.any(x>=w) or np.any(y>=h):raise ValueError('Invalid empty or out-of-image evidence')
    # Frame the patch with enough context to distinguish adjacent pots. Tint measured
    # samples only. A second, untouched crop lets the reader inspect the boundary.
    cx,cy=(int((v.min()+v.max())/2) for v in (x,y)); half=max(65,int(max(np.ptp(x),np.ptp(y))*.80))
    half=min(half,w//2,h//2)
    x0=max(0,min(w-2*half,cx-half));y0=max(0,min(h-2*half,cy-half))
    raw=image[y0:y0+2*half,x0:x0+2*half];marked=raw.copy()
    for xx,yy in zip(x,y):cv2.circle(marked,(int(xx)-x0,int(yy)-y0),1,(60,232,248),-1)
    join=np.hstack([cv2.resize(v,(225,225),interpolation=cv2.INTER_LINEAR) for v in (raw,marked)])
    band=np.full((50,450,3),29,np.uint8)
    cv2.putText(band,f"{f['robot_id']}  |  capture {f['seq']}",(10,19),cv2.FONT_HERSHEY_SIMPLEX,.53,(244,244,244),1,cv2.LINE_AA)
    cv2.putText(band,'RGB crop                         measured part pixels',(10,41),cv2.FONT_HERSHEY_SIMPLEX,.46,(134,209,222),1,cv2.LINE_AA)
    return np.vstack([band,join])


def render(run,score,parts,dest):
    if score['run']!=run.name:raise ValueError('Run mismatch')
    links=[l for l in score['links'] if l['parts']==parts]
    if len(links)!=1:raise ValueError('Must select one recorded part decision')
    pairs=links[0]['witnesses']
    if len(pairs)!=2 or len({f for p in pairs for f in p})!=4:raise ValueError('Expected two disjoint camera pairs')
    _,frames,_=load_inputs(run);trackers={};wanted={fid:k for pair in pairs for fid,k in zip(pair,parts)};got={}
    if len(frames)!=score['captures']:raise ValueError('Cohort mismatch')
    for f in frames:
        if f['source_id'] not in trackers:trackers[f['source_id']]=Local()
        local=trackers[f['source_id']].step(f,sparse_measured(f))
        if f['id'] in wanted:
            key=wanted[f['id']]
            if key not in local:raise ValueError('Local tracker did not reproduce its measured witness')
            got[f['id']]=(f['robot_id'],tile(f,local[key].mask))
        if len(got)==4:break
    rows=[np.hstack([t for _,t in sorted(got[fid] for fid in pair)]) for pair in pairs]
    band=np.full((43,900,3),22,np.uint8)
    cv2.putText(band,'Experimental part evidence  |  two independent pairs  |  not a canonical object ID',
                (11,27),cv2.FONT_HERSHEY_SIMPLEX,.60,(245,245,245),1,cv2.LINE_AA)
    ok,encoded=cv2.imencode('.jpg',np.vstack([band,*rows]),[cv2.IMWRITE_JPEG_QUALITY,91])
    if not ok:raise ValueError('Could not render evidence')
    with dest.open('xb') as out:out.write(encoded.tobytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('score',type=Path)
    p.add_argument('--parts',nargs=2,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if '.runtime' in a.output.resolve().parts or a.output.suffix.lower() not in ('.jpg','.jpeg') or a.output.exists():p.error('Choose a fresh JPEG outside recordings')
    render(a.run,json.loads(a.score.read_bytes()),a.parts,a.output)

"""Run the current eSAM on saved physical RGB; compare *mask* geometry, not owners.

Takes the first and last near-stationary pair of each source session. A pair
is chosen using capture poses/timestamps only, never mask or segment scores.
No ROS process, model download, training or modification of a recording.
"""
import argparse
import ast
import json
from collections import defaultdict
from pathlib import Path
from threading import Lock
from types import SimpleNamespace

import cv2
import numpy as np
from score_steady_segments import coordinates,point_pairs,read_frame


ROOT=Path(__file__).resolve().parents[3]
APP=ROOT/'crossmaps_dino_experimental'


def esam(params):
    import sys
    sys.path.insert(0,str(APP))
    import torch
    from efficient_sam.efficient_sam import build_efficient_sam
    from crossmaps_v2_node import CrossMapsNode
    # Use the node's own default parameters and implementation, no ROS graph.
    defaults={c.args[0].value:ast.literal_eval(c.args[1]) for c in ast.walk(ast.parse(
        (APP/'crossmaps_v2_node.py').read_text())) if isinstance(c,ast.Call) and
        isinstance(c.func,ast.Attribute) and c.func.attr=='declare_parameter' and len(c.args)>1 and
        isinstance(c.args[0],ast.Constant) and str(c.args[0].value).startswith('esam_')}
    opts={**defaults,**params}
    variant=opts['esam_variant']; dim,heads={'vitt':(192,3),'vits':(384,6)}[variant]
    weight=Path(opts.get('esam_checkpoint') or ROOT/'weights'/f'efficient_sam_{variant}.pt')
    model=build_efficient_sam(encoder_patch_embed_dim=dim,encoder_num_heads=heads,checkpoint=str(weight))
    torch.set_num_threads(2)
    node=SimpleNamespace(esam_model=model.eval(),device='cpu',inference_lock=Lock(),
        get_parameter=lambda k:SimpleNamespace(value=opts[k]))
    for f in ('make_esam_grid_prompts','filter_esam_masks','segment_esam_masks'):
        setattr(node,f,getattr(CrossMapsNode,f).__get__(node))
    return node


def read(path):
    with np.load(path,allow_pickle=False) as a:
        return a['rgb'],a['depth'],a['T_local_camera'],a['K']


def static_grid(old,new):
    old_rgb,old_z,old_T,K=old
    rgb,z,T,k=new
    if not np.allclose(K,k) or rgb.shape!=old_rgb.shape:raise ValueError('Calibration changed')
    yy,xx=np.mgrid[0:z.shape[0]:8,0:z.shape[1]:8]
    x,y=xx.ravel(),yy.ravel()
    p=np.c_[(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones(len(x))]*z[y,x,None]
    t=np.linalg.inv(old_T)@T
    p=p@t[:3,:3].T+t[:3,3]
    valid=np.isfinite(p).all(1)&(p[:,2]>.05)
    p,x,y=p[valid],x[valid],y[valid]
    uv=np.rint(coordinates(p,k)).astype(int)
    valid=(uv>=0).all(1)&(uv[:,0]<z.shape[1])&(uv[:,1]<z.shape[0])
    uv,p,x,y=uv[valid],p[valid],x[valid],y[valid]
    u,v=uv[:,0],uv[:,1]
    ok=(np.abs(old_z[v,u]-p[:,2])<=.025)&(np.max(np.abs(old_rgb[v,u].astype(float)-rgb[y,x]),axis=1)<=24)
    return (v[ok],u[ok]),(y[ok],x[ok])


def mask_comparison(old,new,old_masks,new_masks):
    a,b=static_grid(old,new)
    sets=[[m[p] for m in masks if m[p].sum()>=12] for p,masks in ((a,old_masks),(b,new_masks))]
    left,right=sets
    iou=np.zeros((len(left),len(right)))
    for i,p in enumerate(left):
        for j,q in enumerate(right):iou[i,j]=np.sum(p&q)/np.sum(p|q)
    kept=sum(iou[i,j]>=.75 and i==np.argmax(iou[:,j]) for i,p in enumerate(left)
             for j in ([int(np.argmax(iou[i]))] if right else []))
    return dict(stable_grid_points=len(a[0]),old=len(left),new=len(right),mutual_iou75=int(kept))


def overlay_comparison(old,new,masks,*,holdout=False):
    # A paired display replay on the recorded subset of native assigned depth
    # samples; unrecorded votes/history are unknowable, so not the historic UI.
    from surface_tracking import SurfaceConsensus
    from dominant_overlay import DominantOverlay
    from segment_overlay import mask_consensus_ids,measured_segment_display
    tracker,display=SurfaceConsensus(),DominantOverlay()
    rows=[]
    for seq,(f,proposals) in enumerate(zip((old,new),masks),1):
        uv=np.rint(coordinates(f['p'],f['K'])).astype(int)
        x,y=uv[:,0],uv[:,1]
        xyz=f['p']@f['T'][:3,:3].T+f['T'][:3,3]
        ids=f['ids'];alive=set(ids.tolist())
        withheld=((x//8 + 2*(y//8))%3==0) if holdout else np.zeros(len(x),bool)
        used=~withheld
        dec=tracker.propose(proposals,ids[used],xyz[used],x[used],y[used],f['t']/1e9,.05,alive,lambda *_:True)
        tracker.commit(seq,f['t']/1e9,dec,proposals,alive)
        dec=display.update(seq,f['t']/1e9,dec,lambda s:s,.05)
        if not proposals:return None
        shape=proposals[0].shape;seed=np.zeros(shape,np.int32);seed[y[used],x[used]]=ids[used]
        native,_=mask_consensus_ids(shape,proposals,dec,dominant=True)
        changed,_=measured_segment_display(shape,proposals,dec,seed,radius=4)
        rows.append((native[y,x],changed[y,x],withheld))
    ia,ib=point_pairs(old,new)
    eligible=old['ids'][ia]==new['ids'][ib]
    if holdout:eligible&=rows[0][2][ia]&rows[1][2][ib]
    ia,ib=ia[eligible],ib[eligible];ids=old['ids'][ia]
    out=dict(same_native_pairs=len(ids))
    for col,name in enumerate(('dominant','measured_mixed')):
        a,b=rows[0][col][ia],rows[1][col][ib];both=(a>0)&(b>0)
        out[name]=dict(both_painted=int(both.sum()),flips=int(np.sum(both&(a!=b))),
                       correct_both=int(np.sum((a==ids)&(b==ids))))
    return out


def split_dropout(a,b,masks):
    """Labeled stress test: crop actual eSAM proposals into thirds, remove
    current owner votes. Grade against *withheld native IDs*, not object GT."""
    from surface_tracking import SurfaceConsensus,SurfaceConfig
    trackers=[SurfaceConsensus(SurfaceConfig(measured_fragment_recovery=v)) for v in (False,True)]
    xyz=[f['p']@f['T'][:3,:3].T+f['T'][:3,3] for f in (a,b)]
    uv=[np.rint(coordinates(f['p'],f['K'])).astype(int).T for f in (a,b)]
    alive=set(a['ids'].tolist())|set(b['ids'].tolist())
    for tracker in trackers:
        dec=tracker.propose(masks[0],a['ids'],xyz[0],*uv[0],a['t']/1e9,.05,alive,lambda *_:True)
        tracker.commit(1,a['t']/1e9,dec,masks[0],alive)
    # Nonempty strips with at least 8 same-owner samples on >=90% of support.
    children=[];refs=[]
    for mask in masks[1]:
        y,x=np.where(mask)
        if not len(x):continue
        for col in np.array_split(np.arange(x.min(),x.max()+1),3):
            if not len(col):continue
            child=np.zeros_like(mask);child[:,col]=mask[:,col]
            ids,counts=np.unique(b['ids'][child[uv[1][1],uv[1][0]]],return_counts=True)
            if not len(ids) or counts.max()<8 or counts.max()/counts.sum()<.90:continue
            refs.append(int(ids[np.argmax(counts)]));children.append(child)
    rows=[]
    for tracker in trackers:
        dec=tracker.propose(children,np.zeros_like(b['ids']),xyz[1],*uv[1],b['t']/1e9,.05,alive,lambda *_:True)
        rows.append(dict(correct=sum(d['winner']==ref for d,ref in zip(dec,refs)),
                         wrong=sum(d['winner'] is not None and d['winner']!=ref for d,ref in zip(dec,refs))))
    return dict(test_fragments=len(refs),baseline=rows[0],recovery=rows[1])


def select(directory):
    sessions=defaultdict(list)
    for f in sorted((directory/'evidence').glob('frame-*.npz')):
        with np.load(f,allow_pickle=False) as a:
            m=json.loads(a['metadata'].item())
            sessions[m['robot_id'],m['session_id']].append((m['stamp_ns'],f,a['T_local_camera']))
    for (r,s),rows in sorted(sessions.items()):
        rows.sort()
        choices=[]
        for (ts0,f0,t0),(ts1,f1,t1) in zip(rows,rows[1:]):
            rel=np.linalg.inv(t0)@t1
            if (0<(ts1-ts0)/1.e9<=30 and np.linalg.norm(rel[:3,3])<=.02 and
                    np.arccos(np.clip((np.trace(rel[:3,:3])-1)/2,-1,1))<=np.deg2rad(1)):
                choices.append((r,f0,f1))
        if choices:yield choices[0]
        if len(choices)>1:yield choices[-1]


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('recording',type=Path);args=ap.parse_args()
    params=json.loads((args.recording/'config.json').read_text())['perception']['parameters']
    node=esam(params)
    for r,fa,fb in select(args.recording):
        a,b=read(fa),read(fb)
        masks=[node.segment_esam_masks(cv2.cvtColor(frame[0],cv2.COLOR_BGR2RGB))[0] for frame in (a,b)]
        row=mask_comparison(a,b,*masks)
        prior,following=read_frame(fa),read_frame(fb)
        row['sparse_overlay_replay']=overlay_comparison(prior,following,masks)
        row['withheld_overlay_replay']=overlay_comparison(prior,following,masks,holdout=True)
        row['forced_split_dropout']=split_dropout(prior,following,masks)
        print(json.dumps(dict(rover=r,frames=[fa.stem,fb.stem],**row)),flush=True)

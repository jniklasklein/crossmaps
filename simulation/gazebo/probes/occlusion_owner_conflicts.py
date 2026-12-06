"""Offline reversible ablation of overlapping native support, never a global
claim based on distance alone. Keep original rows in the control graph.
"""
from collections import defaultdict
from itertools import combinations
import cv2
import numpy as np


def withheld_native(frames, parents, distinct):
    table={f['id']:f for f in frames};witnesses=defaultdict(list);events=[]
    for p in parents:
        patches=[]
        for w in p['witnesses']:
            f=table[w['frame']]
            if f['source_id']!=p['source_id']:continue
            uv=np.vstack(list(w['uv'].values()))
            z=f['depth'][uv[:,1],uv[:,0]];K=f['K'];T=f['T_local_camera']
            xyz=np.column_stack(((uv[:,0]-K[0,2])*z/K[0,0],(uv[:,1]-K[1,2])*z/K[1,1],z))
            local=np.ascontiguousarray(xyz@T[:3,:3].T+T[:3,3],np.float32)
            patches.append((f,local,f['rgb'][uv[:,1],uv[:,0]].astype(float)))
        if len(patches)<2:continue
        allpts=np.vstack([v[1] for v in patches]);diam=np.linalg.norm(np.ptp(allpts,axis=0))
        if .04<=diam<=.28:witnesses[p['source_id']].append((p,patches,allpts.min(0),allpts.max(0),diam))
    output=[]
    for f in frames:
        rows=[];pose=f['T_local_camera'];k=f['K']
        for s in f['surfaces']:
            rows.append(s);owner=s.get('entity_id')
            if owner is None or str(owner).startswith(('mask:','floor:','wall:')):continue
            pc=s['points_camera']
            if len(pc)<18 or not np.isfinite(pc).all() or (pc[:,2]<=.1).any():continue
            xyz=np.ascontiguousarray(pc@pose[:3,:3].T+pose[:3,3],np.float32)
            uv=np.rint(pc[:,:2]/np.maximum(.1,pc[:,2:])*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]).astype(int)
            h,w=f['depth'].shape
            if (uv<0).any() or (uv>=[w,h]).any():continue
            colors=f['rgb'][uv[:,1],uv[:,0]].astype(float)
            omit=np.zeros(len(xyz),bool)
            for p,ws,lo,hi,diam in witnesses[f['source_id']]:
                if np.linalg.norm(np.ptp(xyz,axis=0))<2.2*diam:continue
                possible=np.flatnonzero(((xyz>=lo-.035)&(xyz<=hi+.035)).all(1))
                if not len(possible) or len(possible)>.30*len(xyz):continue
                votes=[]
                for wf,wp,wcol in ws:
                    dst=xyz[possible];ds,near=cv2.batchDistance(dst,wp,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)
                    t=wf['T_local_camera'];q=(dst-t[:3,3])@t[:3,:3];K=wf['K']
                    x,y=np.rint(q[:,:2]/np.maximum(.1,q[:,2:])*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int).T
                    h,w=wf['depth'].shape
                    inside=(q[:,2]>.1)&(x>=0)&(x<w)&(y>=0)&(y<h)
                    x=x.clip(0,w-1);y=y.clip(0,h-1)
                    # The same measured surface must still be visible, not
                    # just close on the world grid or behind the crate slat.
                    good=inside&(ds[:,0]<.035**2)&(np.abs(wf['depth'][y,x]-q[:,2])<.026)
                    good&=(np.abs(wcol[near[:,0]]-colors[possible]).mean(1)<21)
                    good&=(np.abs(wf['rgb'][y,x].astype(float)-colors[possible]).mean(1)<21)
                    votes.append((wf,good))
                for (wa,a),(wb,b) in combinations(votes,2):
                    if wa['id']!=wb['id'] and distinct(wa,wb):omit[possible[a&b]]=True
            if not omit.any() or omit.mean()>.23 or (~omit).sum()<16:continue
            # A different stable-looking core is required; do not cut a
            # similarly painted, continuous object because of a nearby parent.
            if np.mean(np.abs(np.median(colors[omit],axis=0)-np.median(colors[~omit],axis=0)))<18:continue
            rows[-1]=dict(s,points_camera=pc[~omit])
            events.append(dict(frame=f['id'],owner=owner,sid=s['local_id'],points=pc[omit]))
        output.append(dict(f,surfaces=rows))
    return output,events

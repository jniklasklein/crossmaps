"""Read-only registration health check independent of shared IDs/masks.

Never fit or apply a correction: a disagreeing transform abstains. Matching
and pair selection do not use estimated translations; in particular a wrong
translation cannot select its own convenient pixel correspondences.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def _camera(uv,z,K):
    return np.column_stack(((uv[:,0]-K[0,2])*z/K[0,0],(uv[:,1]-K[1,2])*z/K[1,1],z))


def _sample(f,sift):
    bgr=f['rgb'];dep=f['depth'];K=f['K'];keep=dep.shape
    grey=cv2.cvtColor(cv2.resize(bgr,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY)
    keypoints,desc=sift.detectAndCompute(grey,None)
    uv=np.asarray([k.pt for k in keypoints],np.float32).reshape(-1,2)*2
    if desc is None:desc=np.empty((0,128),np.float32)
    x,y=np.clip(np.rint(uv).astype(int),[2,2],[keep[1]-3,keep[0]-3]).T
    ds=np.stack([dep[y+v,x+u] for v,u in ((0,0),(2,0),(-2,0),(0,2),(0,-2))])
    median=np.median(ds,axis=0)
    ok=np.isfinite(median)&(median>.15)&(median<9)&(np.max(np.abs(ds-median),axis=0)<.08)
    uv=uv[ok];desc=desc[ok]
    # Held-out data is a fixed gradient-rich lattice outside feature endpoints.
    h,w=bgr.shape[:2];yy,xx=np.mgrid[6:h-4:13,7:w-4:13]
    igrey=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY).astype(np.float32)
    feature_rim=cv2.dilate(np.abs(cv2.Sobel(igrey,cv2.CV_32F,1,0))+
                           np.abs(cv2.Sobel(igrey,cv2.CV_32F,0,1)),np.ones((5,5),np.uint8))
    exclusion=np.zeros((h,w),np.uint8)
    for u,v in np.rint(uv).astype(int):cv2.circle(exclusion,(int(u),int(v)),5,1,-1)
    z=dep[yy,xx]; valid=(exclusion[yy,xx]==0)&(feature_rim[yy,xx]>30)&np.isfinite(z)&(z>.15)&(z<9)
    puv=np.column_stack([xx[valid],yy[valid]])
    hint=cv2.resize(bgr,(10,6),interpolation=cv2.INTER_AREA).astype(np.float32)/255
    return dict(id=f['id'],robot=f['robot_id'],K=K,shape=np.array([w,h]),uv=uv,desc=desc,
                xyz=_camera(uv,median[ok],K),hint=hint,probes=_camera(puv,z[valid],K),
                colors=bgr[yy[valid],xx[valid]].astype(np.float32),
                dense_bgr=bgr[::4,::4],dense_depth=dep[::4,::4])


def _mutual(a,b):
    match=cv2.BFMatcher(cv2.NORM_L2)
    def good(x,y):
        if min(len(x),len(y))<2:return {}
        return {k.queryIdx:k.trainIdx for k,l in match.knnMatch(x,y,k=2) if k.distance<.75*l.distance}
    ab=good(a['desc'],b['desc']);ba=good(b['desc'],a['desc'])
    pairs=[(i,j) for i,j in ab.items() if ba.get(j)==i]
    if len(pairs)<10:return None
    ids=np.array(pairs)
    return ids[:,0],ids[:,1]


def prepare(frames):
    cv2.setNumThreads(1)
    sift=cv2.SIFT_create(nfeatures=360,contrastThreshold=.025)
    all_obs=[_sample(f,sift) for f in frames];ids=sorted({f['robot'] for f in all_obs})
    if len(ids)!=2:return []
    a,b=([f for f in all_obs if f['robot']==r] for r in ids)
    if not a or not b:return []
    hints=np.asarray([[np.mean(np.abs(x['hint']-y['hint'])) for y in b] for x in a])
    # Spatially unconstrained, bounded retrieval in both directions.
    pairs={(i,j) for i in range(len(a)) for j in np.argsort(hints[i],kind='stable')[:5]}
    pairs.update((i,j) for j in range(len(b)) for i in np.argsort(hints[:,j],kind='stable')[:5])
    out=[]
    for i,j in sorted(pairs):
        matches=_mutual(a[i],b[j])
        if matches is not None:out.append((a[i],b[j],*matches))
    return out


def _world(x,T):return x@T[:3,:3].T+T[:3,3]


def _reproject(src,dst,S,T):
    """Held-out RGB-D pixels, depth and colour within 8 original pixels.
    A patch must jointly match BOTH at the same target pixel. Occluded rays
    do not refute a match; require enough tested pixels to call it evidence.
    """
    pts=(_world(src['probes'],S)-T[:3,3])@T[:3,:3]
    valid=pts[:,2]>.12;pts=pts[valid];col=src['colors'][valid]
    if len(pts)<12:return 0.,0
    K=dst['K'];uv=pts[:,:2]/pts[:,2:3]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
    xx,yy=np.rint(uv/4).astype(int).T;h,w=dst['dense_depth'].shape
    inside=(xx>=2)&(xx<w-2)&(yy>=2)&(yy<h-2)
    xx,yy,z,col=xx[inside],yy[inside],pts[inside,2],col[inside]
    counted=np.zeros(len(z),bool);agree=np.zeros(len(z),bool)
    tol=.075+.018*z
    for u in (-2,0,2):
        for v in (-2,0,2):
            dz=dst['dense_depth'][yy+v,xx+u]-z
            rgbdiff=np.abs(dst['dense_bgr'][yy+v,xx+u]-col).mean(1)
            counted|=np.isfinite(dz)&(dz>=-tol)
            agree|=(np.abs(dz)<=tol)&(rgbdiff<=28)
    n=int(counted.sum())
    return (float(agree.sum()/n) if n else 0.),n


def gate_prepared(pairs,poses):
    evidence=[]
    for a,b,ia,ib in pairs:
        A=poses.get(a['id']);B=poses.get(b['id'])
        if (A is None or B is None or any(np.shape(m)!=(4,4) or not np.isfinite(m).all()
                                          for m in (A,B))):continue
        da=_world(a['xyz'][ia],A)-_world(b['xyz'][ib],B)
        # Find strongest coherent displacement, NOT the cluster nearest zero.
        diff=da[:,None,:]-da[None,:,:]
        support=np.sum(diff*diff,axis=2)<.085**2
        group=support[np.argmax(support.sum(axis=1))]
        n=int(group.sum())
        if n<10 or n<.45*len(ia):continue
        def distributed(f,idx):
            norm=f['uv'][idx[group]]/f['shape']
            return (len(np.unique((norm*[4,3]).astype(int),axis=0))>=3 and
                    np.ptp(norm,axis=0).max()>.28)
        if not distributed(a,ia) or not distributed(b,ib):continue
        residual=float(np.median(np.linalg.norm(da[group],axis=1)))
        displacement=np.median(da[group],axis=0)
        # Pin geometry acceptance before inspecting held-out pixel witnesses.
        photo=0.;tested=0
        if residual<.13:
            ca,na=_reproject(a,b,A,B);cb,nb=_reproject(b,a,B,A)
            photo=min(ca,cb);tested=min(na,nb)
        evidence.append(dict(a=a['id'],b=b['id'],n=n,residual=residual,photo=photo,tested=tested,
                             point=A[:3,3],other_point=B[:3,3],
                             ok=residual<.13 and tested>=28 and photo>=.55))
    # Equal weight per distinct capture pair; do not allow a parked run to
    # acquire many independent votes by recycling one frame.
    taken=set();votes=[]
    for row in sorted(evidence,key=lambda r:(-r['n'],r['a'],r['b'])):
        if row['a'] in taken or row['b'] in taken:continue
        votes.append(row);taken.update((row['a'],row['b']))
    passed=[r for r in votes if r['ok']]
    baseline=max((np.linalg.norm(r[k]-s[k]) for r in passed for s in passed
                  for k in ('point','other_point')),default=0.)
    healthy=bool(len(passed)>=2 and len(passed)>=.60*len(votes) and baseline>=.35)
    return dict(healthy=healthy,distinct_pairs=len(votes),supporting_pairs=len(passed),
                reason='independent_rgbd_registration_supported' if healthy else 'insufficient_independent_rgbd_registration',
                support_baseline_m=float(baseline),
                median_residual_m=float(np.median([r['residual'] for r in votes])) if votes else None,
                votes=[{k:v for k,v in r.items() if k not in ('point','other_point')} for r in votes])


def registration_guard(frames,poses):
    """Inputs: retained RGB-D frames + fid->estimated T_world_optical_camera."""
    return gate_prepared(prepare(frames),poses)


def experiment(folder,shifts):
    from replay_part_links import load_inputs
    backend,frames,_=load_inputs(folder)
    poses={}
    for f in frames:
        sub=backend.submaps[f['submap_id']]
        if not sub['aligned']:continue
        rel=f.get('T_submap_camera')
        if rel is None:rel=np.linalg.inv(sub['T_local_submap'])@f['T_local_camera']
        poses[f['id']]=sub['T_world_submap']@rel
    ids={f['id'] for f in frames if f['robot_id']=='rover_b'}
    pairs=prepare([f for f in frames if f['id'] in poses]);out=[]
    for dx in shifts:
        wrong={k:v.copy() for k,v in poses.items()}
        for k in ids & set(wrong):wrong[k][0,3]+=dx
        report=gate_prepared(pairs,wrong)
        print(folder.name,dx,{k:v for k,v in report.items() if k!='votes'},flush=True)
        out.append(dict(shift_x_m=dx,**report))
    return dict(run=folder.name,arms=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--shifts',type=float,nargs='+',default=[0.,.4,2.,20.]);p.add_argument('--output',type=Path)
    a=p.parse_args();result=experiment(a.run,a.shifts)
    if a.output:a.output.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')

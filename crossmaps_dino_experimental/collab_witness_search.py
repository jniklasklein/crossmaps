"""Budgeted nomination of other observations that could corroborate one loop.

This module never fits, verifies, publishes or returns a pose. A hypothesis
predicts where two archived *measured* color/depth views might overlap. Run
the ordinary unseeded RGB-D verifier and corroboration rules independently.
Do not pass rejected, operator-vetoed or stale-session hypotheses.
"""
from collections import defaultdict
from itertools import islice
import math

import numpy as np

from collab_geometry import valid_transform

MAX_TARGETS = 24        # expensive bidirectional image sampling per call
MAX_INDEX = 512        # deployed backend's hard maximum retained frame count
MAX_SAMPLES = 960      # ~24-pixel stride at 960x540
MIN_MEASURED = 24


def _metadata(frame):
    if not isinstance(frame, dict) or frame.get('preview_only') or frame.get('integration_allowed') is False:
        return None
    if not all(isinstance(frame.get(k),str) and frame[k] for k in
               ('id','source_id','robot_id','feature_space_id')):
        return None
    z, rgb = frame.get('depth'), frame.get('rgb')
    if (not isinstance(z,np.ndarray) or not isinstance(rgb,np.ndarray) or z.ndim!=2
            or z.dtype.kind!='f' or rgb.dtype!=np.uint8 or rgb.shape!=z.shape+(3,)
            or min(z.shape)<8 or max(z.shape)>4096):
        return None
    try:
        K=np.asarray(frame['K'],dtype=float)
        if K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or not np.allclose(K[2],[0,0,1]):
            return None
        T=valid_transform(frame['T_local_camera'])
    except (KeyError, ValueError, TypeError, OverflowError):
        return None
    return T,K,z,rgb


def _rays(meta):
    _,K,depth,_=meta
    h,w=depth.shape
    # Cheap analytic frustum sample, not a sensor measurement or match.
    y,x=np.mgrid[.15:.85:3j,.15:.85:3j]
    z=np.array([.6,1.5,3.5,6.])
    u,v=(x.ravel()*w-K[0,2])/K[0,0],(y.ravel()*h-K[1,2])/K[1,1]
    return (np.column_stack((u,v,np.ones_like(u)))[:,None,:]*z[None,:,None]).reshape(-1,3)


def _frustum_score(rays,T,meta):
    _,K,depth,_=meta
    xyz=rays@T[:3,:3].T+T[:3,3]
    uvz=xyz@K.T; z=uvz[:,2]
    h,w=depth.shape
    return np.count_nonzero((z>.15)&(z<8.)&(uvz[:,0]>=0)&(uvz[:,0]<w*z)&(uvz[:,1]>=0)&(uvz[:,1]<h*z))


def _sample(meta):
    _,K,z,rgb=meta
    h,w=z.shape
    step=max(1,math.ceil(math.sqrt(h*w/MAX_SAMPLES)))
    y,x=np.mgrid[:h:step,:w:step]
    # For a strongly non-square image a round-up can exceed the nominal
    # count. Subsample uniformly, without favoring the top of the scene.
    y,x=y.ravel(),x.ravel()
    if len(y)>MAX_SAMPLES:
        ids=np.linspace(0,len(y)-1,MAX_SAMPLES,dtype=int)
        y,x=y[ids],x[ids]
    z=z[y,x]; good=np.isfinite(z)&(z>.15)&(z<8.)
    z,y,x=z[good],y[good],x[good]
    pts=np.column_stack(((x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z))
    return pts,rgb[y,x].astype(np.int16)


def _measure(sample,T,target):
    pts,colors=sample
    if len(pts)<MIN_MEASURED:
        return 0.
    _,K,depth,rgb=target
    h,w=depth.shape
    xyz=pts@T[:3,:3].T+T[:3,3]
    z=xyz[:,2]
    forward=(z>.15)&(z<8.)
    # Clip near-zero/huge projections in floating point before casting.
    pix=xyz@K.T
    uv=pix[:,:2]/np.where(forward,z,1.)[:,None]
    keep=forward&(uv[:,0]>=0)&(uv[:,0]<w-.5)&(uv[:,1]>=0)&(uv[:,1]<h-.5)
    x,y=np.rint(uv[keep]).astype(int).T
    measured=depth[y,x]; valid=np.isfinite(measured)&(measured>.15)&(measured<8.)
    if np.count_nonzero(valid)<MIN_MEASURED:
        return 0.
    agreement=(valid & (np.abs(z[keep]-measured)<.15)
               & (np.abs(colors[keep]-rgb[y,x]).mean(axis=1)<32.))
    return np.count_nonzero(agreement)/len(pts)


def rank_witnesses(query,targets,T_targetlocal_querylocal,*,checked=(),target_source_id=None):
    """Return [(candidate, priority)] or []. Higher is *not* pose confidence.

    The relation maps query session-local coordinates into ONE target session.
    Pass target_source_id from the edge to bind the relation to that session.
    Without it the target bank must already belong to one known session; mixed
    target banks fail closed. Caller also checks active sessions, operator and
    geometry decisions, and viewpoint independence before selecting a job.
    """
    q=_metadata(query)
    if q is None:
        return []
    try:
        relation=valid_transform(T_targetlocal_querylocal)
    except (ValueError, TypeError, OverflowError):
        return []
    # Validate sizes first; never silently search an arbitrary index prefix.
    bank=list(islice(targets,MAX_INDEX+1))
    if len(bank)>MAX_INDEX:
        return []
    q_rays=_rays(q)
    q_in_target=relation@q[0]
    rows=[]; sessions=set()
    for target in bank:
        if (not isinstance(target,dict) or target.get('robot_id')==query['robot_id'] or
                target.get('source_id')==query['source_id'] or target.get('feature_space_id')!=query['feature_space_id']
                or (target_source_id is not None and target.get('source_id')!=target_source_id)):
            continue
        t=_metadata(target)
        if t is None:
            continue
        sessions.add((target['robot_id'],target['source_id']))
        if len(sessions)>1:
            return []
        if tuple(sorted((query['id'],target['id']))) in checked:
            continue
        # target_camera <- target_local <- query_local <- query_camera.
        T=np.linalg.inv(t[0])@q_in_target; inv=np.linalg.inv(T)
        score=min(_frustum_score(q_rays,T,t),_frustum_score(_rays(t),inv,q))
        if score:
            p=t[0][:3,3]; forward=t[0][:3,2]
            cell=tuple(np.floor(p/.35).astype(int))+tuple(np.rint(forward*4).astype(int))
            rows.append((score,target['id'],cell,target,t,T,inv))
    # First represent different viewpoints; repeated captures can still be
    # nominated if spare slots remain. Stable ties do not depend on ingestion.
    if not rows:
        return []
    cells=defaultdict(int)
    shortlist=[]
    for row in sorted(rows,key=lambda r:(-r[0],r[1])):
        shortlist.append((cells[row[2]],row))
        cells[row[2]]+=1
    shortlist.sort(key=lambda slot:(slot[0],-slot[1][0],slot[1][1]))
    source=_sample(q)
    proposals=[]
    for _,(_,_,_,target,t,T,inv) in shortlist[:MAX_TARGETS]:
        f=_measure(source,T,t)
        if f<.04:
            continue
        score=min(f,_measure(_sample(t),inv,q))
        if score>=.04:
            proposals.append((target,float(score)))
    return sorted(proposals,key=lambda row:(-row[1],row[0]['id']))

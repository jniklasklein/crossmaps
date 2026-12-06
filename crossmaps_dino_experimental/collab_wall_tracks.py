"""Measured wall-face tracks. Never join a wall by material, infinite plane or room ID.

Source-local handles persist; certificates are recomputed from current aligned
camera poses. Gravity/footprint and a physically tall contiguous band of range
returns are required, so a floor tile, poster or low cabinet isn't a wall.
"""
from collections import defaultdict
import math

import cv2
import numpy as np

from collab_geometry import valid_transform
from collab_structural_surfaces import extract


def _coords(p, n):
    horizontal = np.array([-n[1], n[0], 0.])
    return np.column_stack((p @ horizontal, p[:, 2]))


def _face(p, origin):
    if len(p) < 30:return None
    mid=np.mean(p,axis=0)
    _,_,basis=np.linalg.svd(p-mid,full_matrices=False)
    n=basis[-1]
    if abs(n[2])>.12:return None
    if (origin-mid)@n<0:n=-n
    if np.quantile(abs((p-mid)@n),.95)>.045:return None
    return dict(n=n,mid=mid,pts=np.ascontiguousarray(p,dtype=np.float32),lo=p.min(0),hi=p.max(0))


def _compatible(a,b):
    if a['n']@b['n']<math.cos(math.radians(5)):return False  # observed face, not back of a partition
    delta=a['mid']-b['mid']
    return (max(abs(delta@a['n']),abs(delta@b['n']))<.048 and
            np.all(np.maximum(a['lo'],b['lo'])-np.minimum(a['hi'],b['hi'])<.14))


def _hits(p,q):
    return cv2.batchDistance(p,q,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0] < .16**2


def _area(p,n):
    if len(p)<12:return False
    uv=_coords(p,n)
    return (np.ptp(uv,axis=0)>[.43,.35]).all() and len(np.unique(np.floor(uv/.14),axis=0))>=14


def _local_overlap(a,b):
    if not _compatible(a,b):return False
    left=_hits(a['pts'],b['pts']);right=_hits(b['pts'],a['pts'])
    return (min(left.mean(),right.mean())>=.16 and max(left.mean(),right.mean())>=.32 and
            _area(a['pts'][left],a['n']) and _area(b['pts'][right],b['n']))


def _exposed_top(mask,depth):
    """A long visible top silhouette with farther depth behind it is evidence
    of an object in front of the room, not the room's bounding wall."""
    x=np.flatnonzero(mask.sum(axis=0)>=5)
    if len(x)<12:return False
    y=mask[:,x].argmax(axis=0)
    usable=y>=4
    if usable.mean()<.70:return False
    xx=x[usable];yy=y[usable]
    top=depth[yy,xx];outside=depth[yy-3,xx]
    return float((np.isfinite(outside)&(outside>top+.18)).sum())>=.60*len(x)


class SourceWallTracks:
    def __init__(self):
        self.tracks={};self.stamp_ns=-1;self.next_id=1

    def observe(self,depth,K,T_local_camera,stamp_ns,T_camera_base=None,base_frame=None):
        if (stamp_ns<=self.stamp_ns or str(base_frame).split('/')[-1]!='base_footprint' or
                T_camera_base is None):return [],[]
        try:
            pose,mount=valid_transform(T_local_camera),valid_transform(T_camera_base)
        except (ValueError,TypeError):return [],[]
        if (pose@mount)[2,2]<.98 or np.ndim(depth)!=2 or np.shape(K)!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0:return [],[]
        self.stamp_ns=stamp_ns
        height=(pose@mount)[2,3]; h,w=depth.shape; stride=max(4,math.ceil(max(w/180,h/110)))
        patches,masks=extract(depth,K,pose,'source',str(stamp_ns),stride=stride,kinds=('wall',))
        src=[];overlays=[];used=set()
        for patch in sorted((p for p in patches if p.kind=='wall'),key=lambda p:-p.area)[:5]:
            p=patch.xyz;face=_face(p,pose[:3,3])
            if face is None:continue
            if _exposed_top(masks[patch.index],depth[::stride,::stride]):continue
            rel=p[:,2]-height
            # Need architecture-sized visible support, not just a plane normal.
            if np.quantile(rel,.95)<.95 or np.ptp(_coords(p,face['n'])[:,0])<1.05 or patch.area<.75:continue
            contacts=[k for k,(anchor,examples) in self.tracks.items()
                      if face['n']@anchor['n']>.995 and abs((face['mid']-anchor['mid'])@anchor['n'])<.06
                      and any(_local_overlap(face,old) for old in examples)]
            if len(contacts)>1 or (contacts and contacts[0] in used):continue
            if contacts:
                k=contacts[0];anchor,examples=self.tracks[k]
                if all(np.linalg.norm(face['mid']-q['mid'])>.37 for q in examples):
                    examples.append(face)
                    if len(examples)>8:examples.pop(1)
            else:
                if len(self.tracks)>=64:continue
                k=self.next_id;self.next_id+=1;self.tracks[k]=(face,[face])
            used.add(k)
            # Deterministic stratified grid archive (sampling array order alone
            # can over-sample the central ray in band-shaped components).
            p=p[np.linspace(0,len(p)-1,min(len(p),180),dtype=int)]
            pts=(p-pose[:3,3])@pose[:3,:3]
            eid='wall:'+str(k)
            src.append(dict(local_id='wallseg:'+str(k),entity_id=eid,points_camera=pts.astype('float32'),
                            quality=.90,dino=None,clip=None))
            # Re-test the supporting plane at EVERY painted native pixel.
            small=masks[patch.index]; coarse=small.repeat(stride,0).repeat(stride,1)[:h,:w]
            y,x=np.ogrid[:h,:w]
            ncam=pose[:3,:3].T@face['n']
            z=depth*(ncam[0]*(x-K[0,2])/K[0,0]+ncam[1]*(y-K[1,2])/K[1,1]+ncam[2])
            overlays.append((eid,coarse & np.isfinite(depth) & (depth>.15) &
                             (np.abs(z-(face['mid']-pose[:3,3])@face['n'])<.042)))
        return src,overlays


def _capture(frame, row, pose):
    p=np.asarray(row['points_camera']);f=frame
    if len(p)<30:return
    z=p[:,2];K=f['K'];h,w=f['depth'].shape
    uv=np.rint(p[:,:2]/np.maximum(.1,z[:,None])*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int)
    ok=(z>.15)&((uv>=0)&(uv<[w,h])).all(1)
    p=p[ok];x,y=uv[ok].T
    ok=np.abs(f['depth'][y,x]-p[:,2])<.05
    face=_face(p[ok]@pose[:3,:3].T+pose[:3,3],pose[:3,3])
    if face is not None:
        return dict(face,frame=f,sid=row['local_id'],pose=pose,col=f['rgb'][y[ok],x[ok]].astype(np.float32))


def recorded_wall_overlays(frame):
    """Restore a recorded wall only if its stored depth points agree with
    exactly one remeasured silhouette, exclusively in *this original capture*.
    """
    rows=[r for r in frame.get('surfaces',[]) if str(r.get('entity_id')).startswith('wall:')]
    chain=(frame.get('pose_quality') or {}).get('capture_chain') or {}
    if not rows or frame.get('T_local_camera') is None:return []
    d,K=frame['depth'],frame['K']; h,w=d.shape
    _,overlays=SourceWallTracks().observe(d,K,frame['T_local_camera'],int(frame['stamp_ns']),
                                          frame.get('T_camera_base'),chain.get('base_frame'))
    proposals=defaultdict(list)
    for row in rows:
        p=np.asarray(row['points_camera']);z=p[:,2]
        if len(p)<30 or not np.isfinite(p).all() or (z<=0).any():continue
        xy=np.rint(p[:,:2]/z[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int)
        visible=((xy>=0)&(xy<[w,h])).all(1);x,y=xy[visible].T
        ok=np.abs(d[y,x]-z[visible])<.04
        hits=[i for i,(_,mask) in enumerate(overlays) if np.sum(ok&mask[y,x])>=.90*len(p)]
        if len(hits)==1:proposals[hits[0]].append(row['entity_id'])
    return [(members[0],overlays[i][1]) for i,members in proposals.items() if len(members)==1]


def _view(a,b):
    p=(a['pts']-b['pose'][:3,3])@b['pose'][:3,:3];z=p[:,2]
    f=b['frame'];K=f['K'];h,w=f['depth'].shape
    uv=np.rint(p[:,:2]/np.maximum(.1,z[:,None])*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int)
    ok=(z>.15)&((uv>=0)&(uv<[w,h])).all(1)&_hits(a['pts'],b['pts'])
    ix=np.flatnonzero(ok)
    if len(ix)<12:return 0.
    x,y=uv[ix].T
    matched=(np.abs(f['depth'][y,x]-z[ix])<.04+.012*z[ix]) & (np.abs(a['col'][ix]-f['rgb'][y,x]).mean(1)<27)
    return len(ix[matched])/len(p) if _area(a['pts'][ix[matched]],a['n']) else 0.


def _registered_sessions(backend):
    """A planar range patch cannot diagnose slide along a featureless wall.
    Cross-check the current solve against measured, accepted RGB-D camera transforms.
    This is a consistency check, not independent absolute localization.
    """
    supported=defaultdict(list); counts=defaultdict(int)
    for edge in backend.constraints.values():
        if not (edge['kind']=='loop' and edge.get('active') and edge.get('state')=='accepted' and
                edge.get('corroborations',0)>=2 and edge.get('T_targetcamera_sourcecamera') is not None):continue
        a,b=(backend.keyframes.get(edge.get(k)) for k in ('source_frame','target_frame'))
        if a is None or b is None or a['robot_id']==b['robot_id']:continue
        if any(backend.robots.get(f['robot_id'])!=f['source_id'] for f in (a,b)):continue
        sm,tm=(backend.submaps[f['submap_id']] for f in (a,b))
        if not sm['aligned'] or not tm['aligned']:continue
        key=tuple(sorted((a['source_id'],b['source_id'])))
        counts[key]+=1
        prediction=np.linalg.inv(tm['T_world_submap']@b['T_submap_camera'])@(sm['T_world_submap']@a['T_submap_camera'])
        err=np.linalg.inv(edge['T_targetcamera_sourcecamera'])@prediction
        if np.linalg.norm(err[:3,3])>.14 or np.trace(err[:3,:3])<1+2*math.cos(math.radians(6)):continue
        if a['source_id']!=key[0]:a,b=b,a
        supported[key].append((a,b))
    return {key for key,pairs in supported.items() if len(pairs)>=.65*counts[key] and any(
        a['stamp_ns']!=c['stamp_ns'] and b['stamp_ns']!=d['stamp_ns'] and
        (backend._distinct_views(a,c) or backend._distinct_views(b,d))
        for i,(a,b) in enumerate(pairs) for c,d in pairs[i+1:])}


def _claimed_patch(views,local_id):
    """A native shared owner which already explains the same broad measured
    face across both wall witness views is not a new instance."""
    for v in views:
        clouds=[s['points_camera'] for s in v['frame']['surfaces'] if s.get('entity_id')==local_id]
        if not clouds:return False
        cam=np.vstack(clouds)
        if len(cam)<18:return False
        p=np.ascontiguousarray(cam@v['pose'][:3,:3].T+v['pose'][:3,3],np.float32)
        on=np.abs((p-v['mid'])@v['n'])<.045
        if on.mean()<.85:return False
        p=p[on];a=_hits(p,v['pts']);b=_hits(v['pts'],p)
        if a.mean()<.70 or b.mean()<.40 or not _area(p[a],v['n']) or not _area(v['pts'][b],v['n']):return False
    return True


def wall_certificates(backend,entities,pair_budget=1800,primary_members=()):
    """An exclusive peer and independently changed RGB-D captures; fail closed on budget."""
    lookup={(e['robot_id'],e['session_id'],e['local_id']):uid for uid,e in entities.items() if str(e['local_id']).startswith('wall:')}
    if not lookup:return []
    registered=_registered_sessions(backend)
    if not registered:return []
    data=defaultdict(list)
    for f in backend.keyframes.values():
        sub=backend.submaps[f['submap_id']]
        if not sub['aligned'] or backend.robots.get(f['robot_id'])!=f['source_id']:continue
        pose=sub['T_world_submap']@f['T_submap_camera']
        for row in f['surfaces']:
            k=lookup.get((f['robot_id'],f['session_id'],row['entity_id']))
            if k:data[k].append((f,row,pose))
    caps={k:[o for i in np.linspace(0,len(rows)-1,min(8,len(rows)),dtype=int)
             if (o:=_capture(*rows[i])) is not None] for k,rows in data.items() if len(rows)>=2}
    keys=sorted(k for k,rows in caps.items() if len(rows)>=2);proposals=[];competitors=defaultdict(set);checked=0
    for i,k in enumerate(keys):
        for l in keys[i+1:]:
            if entities[k]['robot_id']==entities[l]['robot_id']:continue
            if tuple(sorted((caps[k][0]['frame']['source_id'],caps[l][0]['frame']['source_id']))) not in registered:continue
            obs=[]
            for a in caps[k]:
                for b in caps[l]:
                    if not _compatible(a,b):continue
                    checked+=1
                    if checked>pair_budget:return []
                    x=_view(a,b)
                    if x<.18:continue
                    y=_view(b,a)
                    if y>=.18 and max(x,y)>=.4:obs.append((min(x,y),a,b))
            if not obs:continue
            # A single rival view can veto, but cannot establish identity.
            competitors[k].add(l);competitors[l].add(k)
            obs.sort(key=lambda row:-row[0]);best=None
            for j,t1 in enumerate(obs):
                for t2 in obs[j+1:]:
                    if all(t1[e]['frame']['stamp_ns']!=t2[e]['frame']['stamp_ns'] for e in (1,2)) and any(
                            backend._distinct_views(t1[e]['frame'],t2[e]['frame']) for e in (1,2)):
                        best=t1,t2;break
                if best:break
            if not best:continue
            sources=[(entities[u]['robot_id'],entities[u]['session_id']) for u in (k,l)]
            duplicate=False
            for pair in primary_members:
                members={(entities[u]['robot_id'],entities[u]['session_id']):entities[u]['local_id']
                         for u in pair if u in entities}
                if all(s in members and _claimed_patch([sample[j] for sample in best],members[s])
                       for s,j in zip(sources,(1,2))):
                    duplicate=True;break
            if duplicate:continue
            pairs=[dict(frames=[a['frame']['id'],b['frame']['id']],fine_overlap=v,dino=None) for v,a,b in best]
            value=min(t[0] for t in best)
            proposals.append(dict(members=[k,l],dino=None,clip=None,overlap=value,confidence=value,
                independently_corroborated=True,confirmation_method='wall_rgbd',
                witnesses=sorted({fid for r in pairs for fid in r['frames']}),capture_examples=pairs,
                witness_surfaces={u:{t[j]['frame']['id']:[t[j]['sid']] for t in best} for j,u in ((1,k),(2,l))},
                capture_pairs=len(obs),best_capture_overlap=best[0][0]))
    return [p for p in proposals if all(len(competitors[u])==1 for u in p['members'])]

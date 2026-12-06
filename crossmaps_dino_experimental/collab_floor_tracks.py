"""Source-owned floor evidence, scoped to a horizontally calibrated base_footprint.

Floor is not a magic global class ID. Each source owns separate connected
footprints. Across sources the actual observed floor patches must coincide in
the current confirmed graph, including capture-time RGB/depth in both views.
"""
from collections import defaultdict
import math

import cv2
import numpy as np

from collab_geometry import valid_transform
from collab_part_appearance import retained_support


def _point(x,y,z,K):
    return np.column_stack(((x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z)).astype('float32')


def _floor_mask(depth,K,mount):
    h,w=depth.shape
    n=mount[:3,2]; offset=n@mount[:3,3]
    # A physically plausible calibrated optical center above the footprint;
    # do not guess floor height from the most prominent horizontal surface.
    if not -.9<offset<-.04:return None
    def test(d,x,y):
        direction=(x-K[0,2])/K[0,0]*n[0]+(y-K[1,2])/K[1,1]*n[1]+n[2]
        expected=offset/np.minimum(-1e-6,direction)
        return (direction<-.012)&np.isfinite(d)&(d>.13)&(d<5.)&(
            np.abs(d*direction-offset)<.018)&(np.abs(d-expected)<.025+.035*expected)
    step=max(2,math.ceil(max(h/130,w/245)))
    d=depth[::step,::step];y,x=np.ogrid[:h:step,:w:step]
    mask=test(d,x,y)
    # Both the footprint height and a clean local supporting neighborhood must
    # agree. Reject thin wall-foot contacts and floating desk tops.
    inner=cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8))
    nlab,labels,stats,_=cv2.connectedComponentsWithStats(inner,8)
    if nlab<2:return None
    idx=1+np.argmax(stats[1:,cv2.CC_STAT_AREA]); pix=labels==idx
    ys,xs=np.nonzero(pix)
    if len(xs)<max(64,.02*d.size) or np.ptp(xs)<.32*d.shape[1] or ys.max()<.82*d.shape[0]:return None
    pts=_point(xs*step,ys*step,d[ys,xs],K)
    base=(pts-mount[:3,3])@mount[:3,:3]
    tiles,keep=np.unique(np.floor(base[:,:2]/.07).astype(int),axis=0,return_index=True)
    if len(tiles)<38 or min(np.ptp(base[:,:2],axis=0))<.30:return None
    if len(keep)>480:keep=keep[np.linspace(0,len(keep)-1,480,dtype=int)]
    y,x=np.ogrid[:h,:w]
    # Only native resolution pixels with their own measured depth are painted.
    dense=pix.repeat(step,0).repeat(step,1)[:h,:w] & test(depth,x,y)
    # Local continuity can use ALL occupied measured cells, not just the
    # tiny archive/transport sample used later for cross-camera inspection.
    return retained_support(pts[keep]),dense,pts


class SourceFloorTracks:
    """One tracker per live source session. No shared pose or simulator inputs."""
    def __init__(self):
        self.tracks={};self.next_id=1;self.stamp=-1

    def observe(self,*,depth,K,T_local_camera,stamp_ns,T_camera_base=None,base_frame=None):
        if (not isinstance(base_frame,str) or base_frame.split('/')[-1]!='base_footprint'
                or stamp_ns<=self.stamp or T_camera_base is None):return [],[]
        try:pose=valid_transform(T_local_camera);mount=valid_transform(T_camera_base)
        except (ValueError,TypeError):return [],[]
        if (np.asarray(depth).ndim!=2 or not np.asarray(depth).size or np.shape(K)!=(3,3) or
                not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0 or (pose@mount)[2,2]<.98):return [],[]
        self.stamp=stamp_ns
        result=_floor_mask(depth,K,mount)
        if result is None:return [],[]
        points,mask,measured=result;loc=measured@pose[:3,:3].T+pose[:3,3]
        height=float(np.median(loc[:,2]))
        cells={tuple(v) for v in np.floor(loc[:,:2]/.15).astype(int)}
        if len(cells)<12:return [],[]
        def connected(known):
            common=cells & known
            if len(common)<max(5,.13*len(cells)):return False
            p=np.array(sorted(common),float)*.15
            cov=np.cov(p.T)
            # Occupied area in two dimensions: one thin shared boundary
            # between adjacent coplanar islands is not a connecting surface.
            return np.linalg.eigvalsh(cov)[0]>=.065**2
        contacts=[k for k,(z,known) in self.tracks.items() if abs(z-height)<.045 and connected(known)]
        if len(contacts)>1:return [],[]  # disconnected components: no guessed permanent union
        if contacts:
            tid=contacts[0];old=self.tracks[tid][1]
            if len(old|cells)<=6000:old.update(cells)
        else:
            if len(self.tracks)>=16:return [],[]
            tid=self.next_id;self.next_id+=1;self.tracks[tid]=(height,cells)
        eid='floor:'+str(tid)
        return [dict(local_id='floorseg:'+str(tid),entity_id=eid,points_camera=points,quality=.90,dino=None,clip=None)],[(eid,mask)]


def _capture(frame,s,pose):
    pts=np.asarray(s['points_camera'])
    if len(pts)<24:return None
    K=frame['K'];h,w=frame['depth'].shape
    x,y=np.rint(pts[:,:2]/pts[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int).T
    valid=(pts[:,2]>.1)&(x>=0)&(x<w)&(y>=0)&(y<h)
    x,y=x[valid],y[valid];p=pts[valid]
    ok=np.abs(frame['depth'][y,x]-p[:,2])<.035
    p,colors=p[ok],frame['rgb'][y[ok],x[ok]].astype('float32')
    if len(p)<24:return None
    xyz=np.ascontiguousarray(p@pose[:3,:3].T+pose[:3,3],dtype='float32')
    normal=(pose@frame['T_camera_base'])[:3,2]
    return dict(f=frame,s=s['local_id'],p=xyz,n=normal,mid=np.median(xyz,axis=0),lo=xyz.min(0),hi=xyz.max(0),
                col=colors,pose=pose)


def _matches_floor_support(surface,mask,depth,K):
    """Only a unique archived owner measured on these same floor pixels can seed an ID."""
    p=np.asarray(surface.get('points_camera'))
    if p.ndim!=2 or p.shape[1]!=3 or len(p)<18 or not np.isfinite(p).all() or min(p[:,2])<=.1:return False
    x,y=np.rint(p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int).T
    inside=(x>=0)&(x<depth.shape[1])&(y>=0)&(y<depth.shape[0]);x,y=x[inside],y[inside]
    return np.sum(mask[y,x]&(np.abs(depth[y,x]-p[inside,2])<.035))>=.9*len(p)


def recorded_floor_overlay(frame):
    """Restore only a *recorded* measured floor using its original depth/K/mount.

    A cache or old session with no local floor owner cannot mint one by
    projection. Refuse a changed/mismatched support or unavailable footprint.
    """
    candidates=[s for s in frame.get('surfaces',()) if str(s.get('entity_id','')).startswith('floor:')]
    chain=(frame.get('pose_quality') or {}).get('capture_chain') or {}
    if (len(candidates)!=1 or str(chain.get('base_frame','')).split('/')[-1]!='base_footprint'
            or frame.get('T_camera_base') is None):return None
    try:mount=valid_transform(frame['T_camera_base'])
    except (ValueError,TypeError):return None
    d,k=frame['depth'],frame['K'];result=_floor_mask(d,k,mount)
    if result is None:return None
    s=candidates[0];mask=result[1]
    if not _matches_floor_support(s,mask,d,k):return None
    return s['entity_id'],mask


def _direction(a,b):
    p=(a['p']-b['pose'][:3,3])@b['pose'][:3,:3]
    z=p[:,2];K=b['f']['K'];h,w=b['f']['depth'].shape
    x,y=np.rint(p[:,:2]/np.maximum(.08,z[:,None])*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]).astype(int).T
    ok=(z>.13)&(x>=0)&(x<w)&(y>=0)&(y<h)
    if ok.sum()<16:return 0.
    idx=np.flatnonzero(ok);x,y=x[ok],y[ok]
    d,_=cv2.batchDistance(np.ascontiguousarray(a['p'][ok]),b['p'],cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)
    ok=(d[:,0]<.135**2)&(np.abs(b['f']['depth'][y,x]-z[idx])<.055+.018*z[idx])
    if ok.sum()<16:return 0.
    # A matched floor swatch must explain actual peer pixels, not just have a
    # similar mean colour somewhere else in the room.
    match=np.mean(np.abs(a['col'][idx]-b['f']['rgb'][y,x]),axis=1)<32.
    if (match&ok).sum()<16 or match[ok].mean()<.7:return 0.
    xy=a['p'][idx[ok&match],:2]
    if min(np.ptp(xy,axis=0))<.25:return 0.
    return float((match&ok).sum()/len(a['p']))


def _same_native_patch(owner,views):
    """A broad native track already owning this calibrated plane in two captures."""
    seen=0
    for v in views:
        parts=[s['points_camera'] for s in v['f']['surfaces'] if s.get('entity_id')==owner]
        if not parts:continue
        p=np.vstack(parts)
        if len(p)<20:continue
        w=p@v['pose'][:3,:3].T+v['pose'][:3,3]
        ground=(np.abs((w-v['mid'])@v['n'])<.025)&np.all((w>=v['lo']-.10)&(w<=v['hi']+.10),axis=1)
        if ground.mean()>=.85 and min(np.ptp(w[ground,:2],axis=0))>.30:
            seen+=1
            if seen>=2:return True
    return False


def floor_certificates(backend,entities,primary_members=(),*,overlap_sink=None):
    """Recompute from the current graph. No session-wide floor-to-floor shortcut."""
    floor={ (e['robot_id'],e['session_id'],e['local_id']):uid for uid,e in entities.items()
            if e['local_id'].startswith('floor:') and backend.robots.get(e['robot_id']) in backend.sessions
            and backend.sessions[backend.robots[e['robot_id']]]['session_id']==e['session_id']}
    if len(floor)<2:return []
    source=defaultdict(list)
    for f in backend.keyframes.values():
        sm=backend.submaps[f['submap_id']]
        if not sm['aligned'] or f.get('T_camera_base') is None:continue
        for s in f['surfaces']:
            uid=floor.get((f['robot_id'],f['session_id'],s['entity_id']))
            if uid is not None:source[uid].append((f,s,sm['T_world_submap']@f['T_submap_camera']))
    obs={}
    for uid,items in source.items():
        select=np.linspace(0,len(items)-1,min(40,len(items)),dtype=int)
        obs[uid]=[c for i in select if (c:=_capture(*items[i])) is not None]
    certs=defaultdict(list);owners=sorted(obs);checked=0;comparisons={}
    def changed(a,b):
        key=tuple(sorted((a['id'],b['id'])))
        if key not in comparisons:comparisons[key]=backend._distinct_views(a,b)
        return comparisons[key]
    for i,k in enumerate(owners):
        for l in owners[i+1:]:
            if entities[k]['robot_id']==entities[l]['robot_id']:continue
            ws=[]
            for a in obs[k]:
                for b in obs[l]:
                    delta=a['mid']-b['mid']
                    if (a['n']@b['n']<.985 or max(abs(delta@a['n']),abs(delta@b['n']))>.045
                            or np.any(np.maximum(a['lo'],b['lo'])-np.minimum(a['hi'],b['hi'])>.04)):continue
                    checked+=1
                    if checked>1800:return []  # don't truncate an unseen rival and guess
                    u=_direction(a,b)
                    if u<.18:continue
                    v=_direction(b,a)
                    if min(u,v)>=.18 and max(u,v)>=.38:
                        ws.append((min(u,v),a,b))
            ws.sort(key=lambda row:-row[0])
            pair=None
            for j,(s,a,b) in enumerate(ws):
                if j>63:return []  # unresolved possible rival, don't guess
                pair=next(((s,a,b,t,c,d) for t,c,d in ws[j+1:] if a['f']['stamp_ns']!=c['f']['stamp_ns']
                           and b['f']['stamp_ns']!=d['f']['stamp_ns'] and
                           (changed(a['f'],c['f']) or changed(b['f'],d['f']))),None)
                if pair:break
            if not pair:continue
            s,a,b,t,c,d=pair
            capture=[dict(frames=[x['f']['id'],y['f']['id']],fine_overlap=v,dino=None) for v,x,y in ((s,a,b),(t,c,d))]
            edge=dict(members=[k,l],dino=None,clip=None,overlap=min(s,t),confidence=min(s,t),
                      independently_corroborated=True,witnesses=sorted({x for v in capture for x in v['frames']}),
                      capture_examples=capture,witness_surfaces={u:{x['f']['id']:[x['s']] for x in entries}
                             for u,entries in ((k,(a,c)),(l,(b,d)))},capture_pairs=len(ws),best_capture_overlap=s)
            certs[k].append(edge);certs[l].append(edge)
    # If a local track corroborates two disconnected peer tracks, do not turn
    # this into a graph bridge. Locally fragmented remains better than false union.
    winners=[edges[0] for k,edges in certs.items() if len(edges)==1 and edges[0]['members'][0]==k
             and len(certs[edges[0]['members'][1]])==1]
    def duplicate(edge):
        # Never issue a second floor ID where a pre-existing current native
        # link already owns the same measured floor on both cameras.
        for members in primary_members:
            if len(members)!=2 or any(u not in entities for u in members):continue
            nn={(entities[u]['robot_id'],entities[u]['session_id']):entities[u]['local_id'] for u in members}
            if all((n:=nn.get((entities[u]['robot_id'],entities[u]['session_id']))) is not None
                   and _same_native_patch(n,obs[u]) for u in edge['members']):return True
        return False
    if overlap_sink is not None:
        # Diagnostic only, after the complete bounded search. A patch can
        # overlap two peers without proving their whole floors connected.
        # Never use exclusions, ranking or a display limit to create winners.
        ambiguous=[edge for k,edges in certs.items() for edge in edges
                   if edge['members'][0]==k and any(len(certs[u])>1 for u in edge['members'])]
        for edge in sorted(ambiguous,key=lambda e:(-e['overlap'],tuple(e['members']))):
            overlap_sink(edge)
    return [e for e in winners if not duplicate(e)]

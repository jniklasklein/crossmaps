"""Source-local evidence for two *visible* parts separated by an occluder.

An optional cue, not an identity decision. The gap is never returned as a mask
or added to either part's points. Inputs are two sets of depth-checked,
reprojected pixels, and matching downsampled Lab and axial depth at capture.
"""
from itertools import combinations

import cv2
import numpy as np


def occluder_evidence(xy1,xy2,lab,depth):
    """Measure a closer depth band between two small separated footprints."""
    if xy1 is None or xy2 is None or min(len(xy1),len(xy2))<8:return None
    if depth.ndim!=2 or lab.shape!=(*depth.shape,3):return None
    pts=np.vstack([xy1,xy2])
    if len(pts)>1024 or pts.dtype.kind not in 'iu' or (pts<0).any() or (pts>=depth.shape[::-1]).any():return None
    pts=pts.astype('i4');lo=pts.min(0);hi=pts.max(0)+1
    if np.max(hi-lo)>50 or np.min(hi-lo)<3:return None
    chunks=[p.astype('i4')-lo for p in (xy1,xy2)]
    shape=tuple((hi-lo)[::-1])
    hulls=[cv2.fillConvexPoly(np.zeros(shape,np.uint8),cv2.convexHull(p),1).astype(bool)
           for p in [*chunks,np.vstack(chunks)]]
    if np.any(hulls[0]&hulls[1]):return None
    centers=[np.median(p,axis=0) for p in (xy1,xy2)]
    axis=centers[1]-centers[0];dist=np.linalg.norm(axis)
    if dist<2:return None
    axis/=dist;normal=np.array([-axis[1],axis[0]])
    widths=[np.quantile(p@normal,[.05,.95]) for p in (xy1,xy2)]
    center_lo=max(float(r[0]) for r in widths);center_hi=min(float(r[1]) for r in widths)
    band=max(0.,center_hi-center_lo)/max(1.,min(r[1]-r[0] for r in widths))
    # Only test the central band common to both projected parts. The flared
    # sides of a convex envelope can see around a real object.
    yy,xx=np.where(hulls[2]&~(hulls[0]|hulls[1]));uv=np.column_stack((xx,yy))+lo
    uv=uv[(uv@normal>=center_lo)&(uv@normal<=center_hi)]
    if len(uv)<4:return None
    z=[np.median(depth[p[:,1],p[:,0]]) for p in (xy1,xy2)]
    if not np.isfinite(z).all() or min(z)<=.1:return None
    t=np.clip((uv-centers[0])@axis/dist,0,1)
    measured=depth[uv[:,1],uv[:,0]]
    valid=np.isfinite(measured)&(measured>.1)
    gap=np.where(valid,(1-t)*z[0]+t*z[1]-measured,np.nan)
    colors=[np.median(lab[p[:,1],p[:,0]],axis=0) for p in (xy1,xy2)]
    delta=np.abs(colors[0]-colors[1])
    # Unknown depth counts against support, never *as* a nearer occluder.
    return dict(gap_px=len(uv),foreground_fraction=float(np.mean(gap>.025+.005*min(z))),
                open_fraction=float(np.mean(gap<-(.04+.005*min(z)))),
                clearance_m=float(np.nanmedian(gap)) if valid.any() else None,
                depth_delta_m=abs(float(z[0]-z[1])),chroma=float(np.linalg.norm(delta[1:])),
                luminance=float(delta[0]),band_overlap=float(band))


def occlusion_pass(stats):
    return bool(stats and stats['foreground_fraction']>=.75 and stats['band_overlap']>=.65
                and stats['chroma']<=10 and stats['luminance']<=35 and stats['depth_delta_m']<=.09)


def occlusion_contradiction(stats):
    """Visible empty space (measured background beyond the gap) is contrary evidence."""
    return bool(stats and stats['open_fraction']>=.65 and stats['band_overlap']>=.65)


def _depth_pixels(points,pose,K,sampled):
    # Reprojection only; never fill a bounding rectangle or an occlusion.
    p=(points-pose[:3,3])@pose[:3,:3];p=p[(p[:,2]>.08)&(p[:,2]<12)]
    if len(p)<8:return None
    uv=np.rint((p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/4).astype(int)
    ok=((uv>=0)&(uv<sampled.shape[::-1])).all(1);uv=uv[ok];z=p[ok,2]
    residual=np.abs(sampled[uv[:,1],uv[:,0]]-z)
    uv=np.unique(uv[residual<(.030+.005*z)],axis=0)
    return uv if len(uv)>=max(8,.13*len(points)) else None


class SourceOcclusionParents:
    """Bounded, source-local shadow tracker. It never changes local or shared IDs.

    Call only on *retained* RGB-D keyframes with measured compact surfaces.
    Requires a second translated/rotated AND image-changed view (caller supplies
    `distinct(frame_id, frame_id)`); pure co-visibility, repeated frames,
    optional unmeasured surfaces or missing ranges cannot promote anything.
    Exported pixels belong only to the visible children. Any observed free-space
    contradiction or competing certified parent withdraws the hypothesis.
    """
    def __init__(self,source_id,capacity=192):
        if type(capacity)!=int or not 1<=capacity<=256:raise ValueError('Invalid occlusion pair capacity')
        self.source=source_id;self.capacity=capacity;self.records={};self.last_stamp=-1
        self.overflow=0

    @staticmethod
    def _parts(f):
        groups={};pose=f['T_local_camera']
        for row in f.get('surfaces',())[:256]:
            k=row.get('entity_id')
            if (not isinstance(k,str) or not k.startswith('mask:part:') or row.get('dino') is None or
                row.get('observation_support')!='current_mask_depth'):continue
            p=np.asarray(row['points_camera'])
            if p.ndim!=2 or p.shape[1]!=3 or not 8<=len(p)<=96 or not np.isfinite(p).all():continue
            # Ambiguous same-frame duplicate owner support is not a measured
            # single part. Do not combine arbitrary disconnected fragments.
            if k in groups:groups[k]=None;continue
            if len(groups)>=24:continue
            cloud=p@pose[:3,:3].T+pose[:3,3]
            d=np.asarray(row['dino'],dtype=np.float32).ravel()
            if not 2<=d.size<=2048 or not np.isfinite(d).all() or np.linalg.norm(d)<1.e-6:continue
            groups[k]=(cloud,np.median(cloud,axis=0),(cloud.min(0),cloud.max(0)),d/np.linalg.norm(d))
        return {k:v for k,v in groups.items() if v is not None}

    def observe(self,f,distinct):
        if f['source_id']!=self.source:raise ValueError('Occlusion tracker cannot mix rover sessions')
        stamp=f['stamp_ns']
        if stamp<=self.last_stamp:return
        self.last_stamp=stamp
        for r in self.records.values():
            if stamp-r['since']>45e9:r.pop('clouds',None)
        parts=self._parts(f)
        for a,b in combinations(sorted(parts),2):
            if (a,b) in self.records:continue
            x,y=parts[a],parts[b]
            if np.linalg.norm(x[1]-y[1])>.24:continue
            if x[3].shape!=y[3].shape:continue
            sim=float(x[3]@y[3])
            if sim<.70:continue
            gap=np.maximum(0,np.maximum(x[2][0],y[2][0])-np.minimum(x[2][1],y[2][1]))
            if np.linalg.norm(gap)>.075:continue
            if len(self.records)>=self.capacity:
                # Reclaim only inactive hypotheses which never certified. An
                # archived conflicting/confirmed pair must not silently vanish.
                victim=next((k for k,v in self.records.items()
                             if 'clouds' not in v and not v['changed'] and not v['contradictions']),None)
                if victim is None:self.overflow+=1;continue
                del self.records[victim]
            self.records[a,b]=dict(robot=f['robot_id'],session_id=f['session_id'],source_id=self.source,
                seed=f['id'],seed_seq=f['seq'],dino=round(sim,4),since=stamp,children=[a,b],
                witnesses=[],contradictions=[],changed=False,clouds=[x[0],y[0]])
        active=[r for r in self.records.values() if 'clouds' in r and not r['contradictions']]
        if not active:return
        z=f['depth'][::4,::4];lab=cv2.cvtColor(np.ascontiguousarray(f['rgb'][::4,::4]),cv2.COLOR_BGR2LAB)
        projections={}
        for r in active:
            for p in r['clouds']:
                if id(p) not in projections:projections[id(p)]=_depth_pixels(p,f['T_local_camera'],f['K'],z)
            px=[projections[id(p)] for p in r['clouds']];stats=occluder_evidence(*px,lab,z)
            if occlusion_contradiction(stats):
                r['contradictions'].append(f['id']);r.pop('clouds',None);continue
            if not occlusion_pass(stats):continue
            ws=r['witnesses']
            changed=any(distinct(v['frame'],f['id']) for v in ws)
            row=dict(frame=f['id'],seq=f['seq'],uv={k:(q*4).astype(np.int32) for k,q in zip(r['children'],px)},
                     foreground_fraction=round(stats['foreground_fraction'],4),clearance_m=round(stats['clearance_m'],4))
            if len(ws)<8:ws.append(row)
            elif changed and not r['changed']:ws[-1]=row
            r['changed']|=changed

    def _qualified(self):
        from collections import Counter
        qualified={k for k,r in self.records.items() if r['changed'] and not r['contradictions']}
        degrees=Counter(child for k in qualified for child in k)
        # If a plausible rival could not even be stored, uniqueness is
        # unknown. Abstain rather than promoting the first admitted pair.
        return qualified,set() if self.overflow else {k for k in qualified if all(degrees[c]==1 for c in k)}

    def summary(self):
        qualified,unambiguous=self._qualified()
        return dict(candidate_pairs=len(self.records),supported_parents=len(unambiguous),
                    conflicting_pairs=len(qualified-unambiguous),free_space_vetoes=sum(bool(r['contradictions']) for r in self.records.values()),
                    capacity_skips=self.overflow)

    def predictions(self):
        candidates=[];parents=[]
        qualified,unambiguous=self._qualified()
        for k,r in self.records.items():
            ok=k in unambiguous
            row={s:r[s] for s in ('robot','session_id','source_id','seed','children')}
            candidates.append(dict(**row,parent=ok,distinct_verified=k in qualified))
            if ok:
                witnesses=[dict(w,uv={c:uv.tolist() for c,uv in w['uv'].items()}) for w in r['witnesses']]
                parents.append(dict(**row,seed_seq=r['seed_seq'],dino=r['dino'],witnesses=witnesses,contradictions=r['contradictions']))
        return dict(candidates=candidates,parents=parents)

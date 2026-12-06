"""Experimental sparse-owner region certificates. Do not promote automatically:
an apparently good control-panel to reservoir match was wrong in held-out replay.

These are candidate links between ORIGINAL local entity IDs. No Gazebo objects,
simulator pose, terminal track decisions, asset names or neighboring-ID pooling.
Depth/color connected regions may be shared as evidence only when both point
ownership and the source entity's visible extent support that attribution.
"""
from collections import defaultdict
from itertools import combinations
import math

import cv2
import numpy as np

from region_footprints import _partition


def _seed_table(frame,z,step):
    K=frame['K'];h,w=z.shape; votes=defaultdict(set); parts=defaultdict(lambda:defaultdict(set))
    for s in frame['surfaces']:
        p=np.asarray(s['points_camera']);p=p[np.isfinite(p).all(1)&(p[:,2]>.1)]
        if not len(p):continue
        uv=np.rint((p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/step).astype(int)
        ok=((uv>=0)&(uv<[w,h])).all(1)
        x,y=uv[ok].T;zz=p[ok,2]; keep=np.abs(z[y,x]-zz)<.025+.005*zz
        cells=set((y[keep]*w+x[keep]).tolist())
        eid=s['entity_id'] if s['quality']>=.3 else None
        votes[eid].update(cells);parts[eid][str(s['local_id'])].update(cells)
    return {k:np.array(sorted(v),int) for k,v in votes.items() if v},parts


def source_regions(frame,masks=None,*,limit=24):
    """Produce compact independent region witnesses (optical frame; meter).

    masks, if supplied, must be boolean on [::step,::step]. Without masks, two
    deterministic RGB-D connected partitions run on a grid <= 240 px wide.
    Each output has one *existing* local owner and positive measured support.
    """
    bgr,depth,K=frame['rgb'],frame['depth'],frame['K']
    step=max(4,math.ceil(max(depth.shape)/240)); z=np.ascontiguousarray(depth[::step,::step],np.float32)
    ok=np.isfinite(z)&(z>.12)&(z<10.);h,w=z.shape
    votes,parts=_seed_table(frame,z,step)
    if not any(k is not None for k in votes):return []
    lab=cv2.cvtColor(np.ascontiguousarray(cv2.GaussianBlur(bgr,(5,5),1.1)[::step,::step]),cv2.COLOR_BGR2LAB).astype(np.float32)
    if masks is None:
        partition_z=np.where(ok,z,0.)
        def candidates():
            for scale in (1.,.53):
                labels=_partition(ok,lab*scale,partition_z); counts=np.bincount(labels.ravel())
                tags=np.flatnonzero((counts>=16)&(counts<.29*z.size))
                # Avoid decoding thousands of irrelevant components: only an
                # actual owner can nominate a region.
                occupied=np.unique(np.concatenate([labels.ravel()[ip] for eid,ip in votes.items() if eid is not None]))
                for t in np.intersect1d(tags,occupied):
                    if t:yield labels==t
        masks=candidates()
    rows=[]
    for mask in masks:
        if mask.shape!=z.shape or mask.dtype!=np.bool_:raise ValueError('Masks must match registered RGB-D grid')
        mask=mask&ok;n=int(mask.sum())
        if not 16<=n<.29*z.size:continue
        flat=mask.ravel()
        hits=sorted([(int(flat[ip].sum()),str(eid),eid) for eid,ip in votes.items()],reverse=True,key=lambda h:h[:2])
        cnt,_,eid=hits[0]; total=sum(h[0] for h in hits)
        if eid is None or cnt<3 or cnt<.85*total or cnt<.48*len(votes[eid]):continue
        support=[sid for sid,ip in parts[eid].items() if np.count_nonzero(flat[list(ip)])>=2]
        if not support:continue
        y,x=np.nonzero(mask);zz=z[y,x]
        p=np.column_stack([(x*step-K[0,2])*zz/K[0,0],(y*step-K[1,2])*zz/K[1,1],zz])
        lo,hi=np.percentile(p,[4,96],axis=0); span=np.linalg.norm(hi-lo)
        if not .05<span<1.68:continue
        seed= votes[eid][flat[votes[eid]]];sy,sx=np.divmod(seed,w)
        if min((np.ptp(sx)+1)/(np.ptp(x)+1),(np.ptp(sy)+1)/(np.ptp(y)+1))<.27:continue
        ring=mask&~cv2.erode(mask.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
        outside=np.where(~mask&ok,z,0)
        front=(cv2.dilate(outside,np.ones((5,5),np.uint8))>z+.045)&ring
        boundary=float(front.sum()/max(1,ring.sum()))
        c=lab[mask];bins=np.clip((c/[48,22,22]).astype(int),0,[5,11,11])
        hist=np.bincount(bins[:,0]*144+bins[:,1]*12+bins[:,2],minlength=864)
        quality=cnt/total*.35+cnt/len(votes[eid])*.35+min(1.,cnt/18.)*.2+.1*boundary
        idx=np.linspace(0,len(p)-1,min(112,len(p)),dtype=int)
        rows.append(dict(eid=str(eid),parts=support,xyz=p[idx].astype(np.float32),center=np.median(p,0),span=span,
                         lab=np.median(c,0),hist=np.sqrt(hist/hist.sum()).astype(np.float32),boundary=boundary,
                         quality=quality,cells=cnt,purity=cnt/total,coverage=cnt/len(votes[eid]),
                         fid=frame['id'],robot=frame['robot_id'],session=frame['session_id'],space=frame['feature_space_id']))
    chosen=[]
    for r in sorted(rows,key=lambda r:-r['quality']):
        if any(c['eid']==r['eid'] and np.linalg.norm(c['center']-r['center'])<.06 for c in chosen):continue
        chosen.append(r)
        if len(chosen)>=limit:break
    return chosen


def _match(a,b):
    gap=np.linalg.norm(a['mid']-b['mid']);size=min(a['span'],b['span'])/max(a['span'],b['span'])
    radius=float(np.clip(.04+.1*min(a['span'],b['span']),.05,.10))
    if gap>.07+.42*max(a['span'],b['span']) or gap>.55 or size<.42:return 0.
    color=float(np.linalg.norm((a['lab']-b['lab'])*[.62,1,1]))
    appearance=.65*math.exp(-.5*(color/20)**2)+.35*float(a['hist']@b['hist'])
    if appearance<.58:return 0.
    da,db=[cv2.batchDistance(x['p'],y['p'],cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
           for x,y in ((a,b),(b,a))]
    aa,bb=da<radius**2,db<radius**2
    if min(aa.sum(),bb.sum())<5 or min(aa.mean(),bb.mean())<.27 or max(aa.mean(),bb.mean())<.58:return 0.
    err=np.sqrt(np.median(np.r_[da[aa],db[bb]]))
    return .34*appearance+.22*min(aa.mean(),bb.mean())+.19*max(aa.mean(),bb.mean())+.17*(1-err/radius)+.08*size


def region_certificates(rows,poses,frames,distinct,*,limit=6):
    """Match bounded representative regions per actual (rover, session, entity).

    A certificate retains two independently captured witness pairs; at least one
    endpoint must have moved between its corroborating captures. Alternative parents
    compete in both directions; unconfirmed, ambiguous assignments abstain.
    """
    tracks=defaultdict(list)
    for row in rows:
        T=poses.get(row['fid'])
        if T is None:continue
        r=dict(row,p=np.ascontiguousarray(row['xyz']@T[:3,:3].T+T[:3,3],np.float32),mid=row['center']@T[:3,:3].T+T[:3,3])
        tracks[(r['robot'],r['session'],r['space'],r['eid'])].append(r)
    for key,rr in tracks.items():
        ranked=sorted(rr,key=lambda r:(-r['quality'],r['fid']))
        pick=[];other=[]
        for r in ranked:
            if all(r['fid']!=p['fid'] and distinct(frames[r['fid']],frames[p['fid']]) for p in pick):
                pick.append(r)
                if len(pick)>=limit:break
            elif len(other)<limit:other.append(r)
        tracks[key]=(pick+other)[:limit]
    choices=defaultdict(list);found={}
    for a,b in combinations(sorted(tracks),2):
        if a[0]==b[0] or a[2]!=b[2]:continue
        pairs=[]
        for x in tracks[a]:
            for y in tracks[b]:
                s=_match(x,y)
                if s>.63:pairs.append((s,x,y))
        if not pairs:continue
        pairs.sort(key=lambda q:-q[0]);q=pairs[0]
        independent=None
        for s,x,y in pairs:
            if (s>=.68 and s<=q[0] and x['fid']!=q[1]['fid'] and y['fid']!=q[2]['fid'] and
                (distinct(frames[x['fid']],frames[q[1]['fid']]) or distinct(frames[y['fid']],frames[q[2]['fid']]))):
                independent=(s,x,y);break
        rank=q[0]+(.035*independent[0] if independent is not None else 0)
        found[a,b]=(rank,q,independent)
        for k in (a,b):choices[k].append((rank,(a,b)))
    result=[]
    for (a,b),(rank,q,other) in found.items():
        if other is None or q[0]<.83:continue
        if any(rank-max([v for v,k in choices[m] if k!=(a,b)]+[0.])<.055 for m in (a,b)):continue
        pairs=[q,other]
        if any(max(p[j]['boundary'] for p in pairs)<.12 for j in (1,2)):continue
        result.append(dict(left=a,right=b,rank=float(rank),
                           pairs=[dict(score=float(s),frames=[x['fid'],y['fid']],parts=[x['parts'],y['parts']]) for s,x,y in pairs]))
    return result

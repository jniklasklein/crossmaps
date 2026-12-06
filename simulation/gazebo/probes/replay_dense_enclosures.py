"""Experimental reversible part parents from repeated dual-rover visual enclosures.

Consumes only a frozen estimator prediction and original RGB-D masks/calibration/
estimated map poses. A parent requires both children to project inside the SAME
tight region in >=2 retained captures per rover. Complete-link grouping prevents adjacency
chains. Child links and exact observations remain intact under each parent.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from replay_dense_observations import DEFAULT_CACHE,STRIDE


def visible_pixels(points,pose,K,depth):
    p=(points-pose[:3,3])@pose[:3,:3]
    p=p[(p[:,2]>.08)&(p[:,2]<12)]
    if len(p)<8:return None
    uv=np.rint((p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/STRIDE).astype(int)
    ok=((uv>=0)&(uv<depth.shape[::-1])).all(1)
    xy=uv[ok];z=p[ok,2]
    if len(xy)<8:return None
    # Only actual depth-agreeing projections vote. No fill or extrapolation of missing depth.
    dz=np.abs(depth[xy[:,1],xy[:,0]]-z)
    xy=np.unique(xy[dz<(.030+.005*z)],axis=0)
    if len(xy)<max(8,.13*len(points)):return None
    return xy


def view_evidence(points,view):
    pose,K,depth,masks,sizes=view
    xy=visible_pixels(points,pose,K,depth)
    if xy is None:return None
    x,y=xy.T
    area=max(len(x),cv2.contourArea(cv2.convexHull(xy.astype(np.int32))))
    hit=masks[:,y,x].mean(axis=1)
    ids=np.flatnonzero((hit>=.78)&(sizes>=.35*area)&(sizes<=12*area))
    return ids,area


def enclosure_candidate(a,b,left,right,regions,contact=False):
    evidence={}
    for robot in ('rover_a','rover_b'):
        p,q=a[robot],b[robot]
        # Proposals must physically touch within capture/pose tolerance.
        if np.linalg.norm(np.median(p,axis=0)-np.median(q,axis=0))>1.2:return None
        gap=np.maximum(0,np.maximum(p.min(0),q.min(0))-np.minimum(p.max(0),q.max(0)))
        clearance=.16 if contact else .075
        if np.linalg.norm(gap)>clearance:return None
        d=cv2.batchDistance(p,q,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0]
        if np.percentile(d,5)>clearance**2:return None
        witnesses=[];apart=0
        for fid in sorted(left[robot].keys() & right[robot].keys()):
            i,sz=left[robot][fid];j,tz=right[robot][fid]
            sizes=regions[robot][fid][-1]
            # Avoid common background, a whole shelf, etc. At least 60% of the
            # enclosing region must be explained by the two projected pieces.
            valid=[k for k in np.intersect1d(i,j) if sizes[k]<=(2.2 if contact else 1.65)*(sz+tz)]
            if valid:
                k=min(valid,key=lambda k:sizes[k])
                witnesses.append((fid,int(k)))
            elif any(sizes[k]<1.4*sz for k in i) and any(sizes[k]<1.4*tz for k in j):
                apart+=1
        if len(witnesses)<2 or len(witnesses)<(1.15 if contact else 2.)*apart:return None
        evidence[robot]=witnesses
    return evidence


def apply_grouping(prediction,clouds,views,rows,contact=False):
    if any(e['state']!='confirmed' for e in rows): raise ValueError('Only geometry-confirmed members can form parents')
    projected=[]
    for row in rows:
        cf=clouds[row['id']]
        projected.append({r:{fid:obs for fid,v in frames.items() if (obs:=view_evidence(cf[r],v)) is not None}
                          for r,frames in views.items()})
    return _group_from_votes(prediction,clouds,views,rows,projected,contact)


def _group_from_votes(prediction,clouds,views,rows,projected,contact):
    proofs={}
    for i,a in enumerate(rows):
        for j in range(i):
            link=enclosure_candidate(clouds[a['id']],clouds[rows[j]['id']],projected[i],projected[j],views,contact)
            if link:proofs[j,i]=link
    return make_parents(prediction,rows,proofs)


def make_parents(prediction,rows,proofs):
    """Require all members of a parent to have two-sided pairwise evidence."""
    groups=[]
    for i in sorted(range(len(rows)),key=lambda i:(-rows[i]['score'],rows[i]['id'])):
        eligible=[g for g in groups if len(g)<8 and all(tuple(sorted((i,j))) in proofs for j in g)]
        if eligible:max(eligible,key=lambda g:(len(g),-min(g))).append(i)
        else:groups.append([i])
    made=[];merged=[]
    for group in groups:
        if len(group)==1:made.append(rows[group[0]]);continue
        parts=[rows[i] for i in group]; keys=sorted(e['id'] for e in parts)
        members=[]
        for r in ('rover_a','rover_b'):
            seen={(w['frame_id'],w['obs_id']) for e in parts for m in e['members'] if m['robot_id']==r for w in m['witnesses']}
            members.append(dict(robot_id=r,witnesses=[dict(frame_id=f,obs_id=s) for f,s in sorted(seen)]))
        parent=dict(id=hashlib.sha256(json.dumps(keys).encode()).hexdigest()[:20],
                    state='confirmed',score=min(e['score'] for e in parts),members=members,
                    parts=parts,enclosures=[dict(pair=[rows[i]['id'],rows[j]['id']],support=proofs[tuple(sorted((i,j)))])
                       for n,i in enumerate(group) for j in group[:n]])
        made.append(parent);merged.append(keys)
    out=dict(prediction,predictions=made+[e for e in prediction['predictions'] if e['state']!='confirmed'])
    out['stats']=dict(prediction['stats'],enclosure_parents=merged,states=dict(Counter(e['state'] for e in out['predictions'])))
    return out


def replay(run,cache,pred,contact=False):
    from replay_part_links import load_inputs
    if pred['run_id']!=run.name:raise ValueError('Run mismatch')
    rows=[e for e in pred['predictions'] if e['state']=='confirmed']
    needed=defaultdict(list)
    for e in rows:
        for m in e['members']:
            for w in m['witnesses']:needed[w['frame_id']].append((e['id'],m['robot_id'],int(w['obs_id'])))
    b,frames,_=load_inputs(run); views=defaultdict(dict);points=defaultdict(lambda:defaultdict(list))
    def load_masks(fid):
        with np.load(cache/run.name/f'{fid}.npz',allow_pickle=False) as p:
            if int(p['stride'])!=STRIDE or str(p['frame_id'])!=fid:raise ValueError('Mask/capture mismatch')
            return p['masks']
    for f in frames:
        sub=b.submaps[f['submap_id']]
        if not sub['aligned']:continue
        fid=f['id'];r=f['robot_id'];K=f['K'];z=f['depth'][::STRIDE,::STRIDE]
        rel=f.get('T_submap_camera')
        if rel is None:rel=np.linalg.inv(sub['T_local_submap'])@f['T_local_camera']
        pose=sub['T_world_submap']@rel
        views[r][fid]=(pose,K,z)
        if fid not in needed:continue
        masks=load_masks(fid)
        for eid,robot,sid in needed[fid]:
            if robot!=r:raise ValueError('Wrong capture source')
            y,x=np.where(masks[sid]&np.isfinite(z)&(z>.08));ix=np.linspace(0,len(y)-1,min(140,len(y)),dtype=int)
            y,x=y[ix],x[ix];d=z[y,x]
            pc=np.column_stack(((x*STRIDE-K[0,2])*d/K[0,0],(y*STRIDE-K[1,2])*d/K[1,1],d))
            points[eid][r].append(pc@pose[:3,:3].T+pose[:3,3])
    clouds={eid:{r:np.ascontiguousarray(np.concatenate(p),np.float32) for r,p in rr.items()} for eid,rr in points.items()}
    # Stream one decoded mask stack at a time, instead of retaining one per
    # capture (hundreds of MiB even on a short route). Only small lists of
    # containing region IDs and pixel areas persist between captures.
    projected=[defaultdict(dict) for _ in rows]
    sizes=defaultdict(dict)
    for r,rv in views.items():
        for fid,(pose,K,z) in rv.items():
            masks=load_masks(fid)
            area=masks.sum(axis=(1,2))
            sizes[r][fid]=(area,)
            for i,row in enumerate(rows):
                obs=view_evidence(clouds[row['id']][r],(pose,K,z,masks,area))
                if obs is not None:projected[i][r][fid]=obs
    return _group_from_votes(pred,clouds,sizes,rows,projected,contact)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('prediction',type=Path)
    p.add_argument('--cache',type=Path,default=DEFAULT_CACHE);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--contact',action='store_true',help='Broader contact enclosure ablation.')
    a=p.parse_args();cv2.setNumThreads(1);result=replay(a.run,a.cache,json.loads(a.prediction.read_bytes()),a.contact)
    with a.out.open('x') as f:json.dump(result,f,allow_nan=False)
    print(result['stats']['states'],'parents:',len(result['stats']['enclosure_parents']),flush=True)

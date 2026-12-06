"""Experimental instance linking on measured part-to-part witnesses.

This is a read-only layer above the local segment/entity assignments. No growing
object cloud, raw-ID rewrite, transitive union, estimated transform fit, or
oracle input. All distances are in metres, using the supplied *estimated*
optimized camera poses. Evaluation may rebuild a graph from these decisions.
"""
from collections import defaultdict
from itertools import combinations
import math
import numpy as np

from collab_backend import cosine, identifier
from collab_geometry import pose_delta, transform, voxel_sample


def distinct(a,b):
    if a['id']==b['id']:
        return False
    moved,turned=pose_delta(a['T_local_camera'],b['T_local_camera'])
    ia,ib=a.get('_view_thumbnail'),b.get('_view_thumbnail')
    return (moved>=.12 or turned>=math.radians(6.)) and (
        ia is not None and ib is not None and ia.shape==ib.shape and float(np.abs(ia-ib).mean())>=.12)


def _spans(points):
    # Robust extents in the cloud's own axes (largest first), not camera XYZ.
    centered=points-np.median(points,axis=0)
    axes=np.linalg.svd(centered,full_matrices=False)[2]
    lo,hi=np.percentile(centered@axes.T,(5,95),axis=0)
    return sorted((hi-lo).tolist(),reverse=True)


def _collect(frames,poses,memberships):
    tracks=defaultdict(list)
    for f in frames:
        pose=poses.get(f['id'])
        if pose is None:
            continue
        for s in f['surfaces']:
            sid=str(s['local_id'])
            eid=memberships.get((f['id'],sid),s.get('entity_id'))
            if eid is None or not (s.get('quality',0.)>=.30):
                continue
            uid=identifier('entity',f['robot_id'],f['session_id'],str(eid))
            p=voxel_sample(s['points_camera'],size=.03,limit=112)[0]
            if len(p)<6 or s.get('dino') is None:
                continue
            p=transform(p,pose).astype(np.float32)
            tracks[f['robot_id'],f['session_id'],f['feature_space_id'],uid,sid].append(
                dict(fid=f['id'],frame=f,sid=sid,uid=uid,pts=p,lower=p.min(0),upper=p.max(0),
                     center=np.median(p,axis=0),whole=_spans(p),dino=s['dino'],clip=s.get('clip')))
    out=[]
    for key,rows in sorted(tracks.items()):
        # Keep recent + geometrically distinct views before parked duplicates.
        rows.sort(key=lambda o:(o['frame']['stamp_ns'],o['fid']),reverse=True)
        selected,parked=[],[]
        for x in rows:
            if len(selected)>=8:
                break
            if all(distinct(x['frame'],y['frame']) for y in selected):
                selected.append(x)
            elif len(parked)<8:
                parked.append(x)
        for x in (selected+parked)[:8]:
            out.append((key[0],key[2],x))
    return out


def _contact(a,b):
    # Axis bounds are for cheap rejection only; no box overlap establishes a match.
    gap=np.maximum(0,np.maximum(a['lower'],b['lower'])-np.minimum(a['upper'],b['upper']))
    if float(gap@gap)>.06**2 or np.linalg.norm(a['center']-b['center'])>.65:
        return None
    dino=cosine(a['dino'],b['dino']); clip=cosine(a['clip'],b['clip'])
    if dino is None or dino<.77 or (clip is not None and clip<.5):
        return None
    p,q=a['pts'],b['pts']
    delta=p[:,None,:]-q[None,:,:]
    d2=np.einsum('ijk,ijk->ij',delta,delta)
    da,db=d2.min(axis=1),d2.min(axis=0)
    ma,mb=da<.06**2, db<.06**2
    na,nb=int(ma.sum()),int(mb.sum())
    ca,cb=float(ma.mean()),float(mb.mean())
    if min(na,nb)<6 or min(ca,cb)<.19 or max(ca,cb)<.43:
        return None
    r=float(np.sqrt(np.median(np.r_[da[ma],db[mb]])))
    if r>.046:
        return None
    common=np.vstack([p[ma],q[mb]])
    spans=_spans(common)
    # Exclude single lines of touching bookshelves / boxes. Small depth
    # differences on a flat patch need not turn it into a volumetric object.
    if spans[1]<.032:
        return None
    v=a['center']-b['center']; center_gap=float(np.linalg.norm(v))
    if center_gap>.075:
        v=v/center_gap
        pa,pb=np.percentile(p@v,(8,92)),np.percentile(q@v,(8,92))
        width=min(np.ptp(pa),np.ptp(pb))
        # Touching adjacent sides are not an interior patch of the same surface.
        if width>.035 and min(pa[1],pb[1])-max(pa[0],pb[0]) < .10*width:
            return None
    score=(.40*dino+.25*min(ca,cb)+.15*max(ca,cb)+.20*(1-r/.06))
    return dict(frames=[a['fid'],b['fid']],local_ids=[a['sid'],b['sid']],dino=dino,clip=clip,
                coverage=[ca,cb],hits=[na,nb],residual_m=r,score=score,
                center_world=np.median(common,axis=0).tolist(),extent_m=spans[:2],whole_extent_m=[a['whole'],b['whole']])


def _pair_support(witnesses,by_id):
    good=[w for w in witnesses if w['dino']>=.80 and min(w['hits'])>=7 and min(w['coverage'])>=.24
          and not any(s[0]>.95 and s[1]>.45 and s[2]<.055 for s in w['whole_extent_m'])]
    for i,w in enumerate(good):
        for prev in good[:i]:
            if w['feature_space_id']!=prev['feature_space_id']:
                continue
            if not all(distinct(by_id[x],by_id[y]) for x,y in zip(w['frames'],prev['frames'])):
                continue
            a,b=w['local_ids'];c,d=prev['local_ids']
            # One-to-many parts across sources are a useful hypothesis but
            # not independent part corroboration on their own.
            if (a==c)!=(b==d):
                continue
            if a==c and np.linalg.norm(np.subtract(w['center_world'],prev['center_world']))>.22:
                continue
            if a!=c and np.linalg.norm(np.subtract(w['center_world'],prev['center_world']))>.65:
                continue
            return (w,prev)
    return ()


def part_links(frames,transforms,memberships=None,*,mode='symmetric'):
    """Return graph-ready candidate rows in canonical member order.

    Mutually ambiguous parents remain pending. Only direct, disjoint accepted
    edges are returned; scores are diagnostic evidence ranks, not probabilities.
    """
    if mode not in ('symmetric','anchor'):
        raise ValueError('Unknown part matching rule')
    frames=list(frames); by_id={f['id']:f for f in frames}
    observations=_collect(frames,transforms,memberships or {})
    sources=defaultdict(list)
    for robot,space,o in observations:
        sources[robot,space].append(o)
    pool=defaultdict(list)
    for (r1,s1),(r2,s2) in combinations(sorted(sources),2):
        if r1==r2 or s1!=s2:
            continue
        left,right=sources[r1,s1],sources[r2,s2]
        centers=np.asarray([r['center'] for r in right],np.float32)
        for x in left:
            for n in np.flatnonzero(((centers-x['center'])**2).sum(axis=1)<=.65**2):
                y=right[n]
                a,b=(x,y) if x['uid']<y['uid'] else (y,x)
                w=_contact(a,b)
                if w is not None:
                    w['feature_space_id']=s1
                    pool[a['uid'],b['uid']].append(w)
    ranks={}; choices=defaultdict(list); support={}
    for key,all_w in pool.items():
        all_w.sort(key=lambda w:(-w['score'],w['frames'],w['local_ids']))
        support[key]=_pair_support(all_w,by_id)
        score=all_w[0]['score']
        if support[key]:
            score+=.04*min(s['score'] for s in support[key])
        ranks[key]=score
        for member in key:
            choices[member].append((score,key))
    unique={}
    for member,candidates in choices.items():
        ranked=sorted(candidates,key=lambda s:(-s[0],s[1]))
        if len(ranked)==1 or ranked[0][0]-ranked[1][0]>=.045:
            unique[member]=ranked[0][1]
    result=[]
    for key,all_w in sorted(pool.items()):
        clear=all(unique.get(m)==key for m in key)
        reason='competing_parent' if not clear else 'insufficient_independent_part_views'
        active=bool(clear and support[key])
        cert=None
        if active:
            reason='distinct_part_views'
        elif clear and mode=='anchor':
            from collab_anchor_parts import anchor_certificate
            for space in sorted({w['feature_space_id'] for w in all_w}):
                cert=anchor_certificate([w for w in all_w if w['feature_space_id']==space],by_id)
                if cert:
                    break
            if cert:
                active=True
                reason='stationary_part_anchor'
        # Always include the actual supporting distinct pair when evidence is bounded.
        selected=list(support[key])
        if cert:
            selected=[w for w in all_w if w['frames'] in cert['frames'] and w['local_ids']==cert['local_ids']
                      and w['feature_space_id']==space][:3]
        for w in all_w:
            if len(selected)>=48:
                break
            if w not in selected:
                selected.append(w)
        result.append(dict(id=identifier('entity_link',*key),members=list(key),state='accepted' if active else 'proposed',
                           active=active,alignment_valid=True,compatible_current=True,score=ranks[key],reason=reason,
                           witness_parts=selected,witness_count=len(all_w),reciprocal_unique=clear,
                           anchor_certificate=cert))
    return result


def match_parts(backend,frames,memberships=None,*,mode='symmetric'):
    frames=list(frames); poses={}
    for f in frames:
        submap=backend.submaps[f['submap_id']]
        if submap['aligned']:
            rel=f.get('T_submap_camera')
            if rel is None:
                rel=np.linalg.inv(submap['T_local_submap'])@f['T_local_camera']
            poses[f['id']]=submap['T_world_submap']@rel
    return part_links(frames,poses,memberships,mode=mode)

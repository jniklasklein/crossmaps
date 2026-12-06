"""Retained-view part hypotheses, derived without changing source graph IDs.

The streaming object_assembly module already considers contact/appearance in
co-visible sources. This independent layer asks a different question: does a
*later object view* actually cover the spatial footprint of an earlier part?
This matters when local tracking fragmented a single object between visits.
Contact between two adjacent surfaces alone is deliberately insufficient.
The model has no dependency on the simulator or any world labels.
"""
from collections import defaultdict
from itertools import combinations
import math

import numpy as np


POLICY = dict(max_tracks=192, history=8, points=96, min_points=7,
              radius=.085, min_dino=.82, min_span=.08,
              max_edge_m=1.8, coarse_distance=.70, ambiguity=.055)


def _normal(v):
    if v is None:
        return None
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(v)
    return v/norm if v.size and np.isfinite(norm) and norm > 1e-7 else None


def _views(a, b):
    if a['id'] == b['id'] or a['stamp'] == b['stamp']:
        return False
    ta, tb = a['pose'], b['pose']
    return (np.linalg.norm(ta[:3,3]-tb[:3,3]) >= .09 or
            (np.trace(ta[:3,:3].T @ tb[:3,:3])-1)/2 < math.cos(math.radians(6.)))


def _sample(p, n):
    if len(p) <= n:
        return p
    idx = np.linspace(0, len(p)-1, n, dtype=int)
    return p[idx]


def mask_pairs_from_pixels(masks, pixels_by_sid):
    """Compact votes from existing instance masks, never an additional model call.

    Pixel coordinates are (u,v) on the *same capture*. An enclosing mask
    that also explains a comparable third part or too much scene is not a
    positive pair witness. Two distinct individually selective masks with
    no plausible common enclosing object count as separation. A missing
    mask, occlusion, or missing depth is not a separation vote.
    """
    if masks is None or not len(masks) or len(masks)>36 or len(pixels_by_sid)>36:
        return []
    shape=np.shape(masks[0])
    if len(shape)!=2:
        return []
    h,w=shape
    if h<=0 or w<=0:
        return []
    rows=[]
    for sid,uv in sorted(pixels_by_sid.items(), key=lambda t:str(t[0])):
        uv=np.asarray(uv)
        if uv.ndim!=2 or uv.shape[1]!=2 or not np.issubdtype(uv.dtype,np.integer):
            continue
        uv=_sample(uv,180)
        uv=np.unique(uv[(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)],axis=0)
        if len(uv)<7:
            continue
        rows.append((str(sid),uv,uv.min(0),uv.max(0)))
    if len(rows)<2:
        return []
    by_mask=[]
    for mask in masks:
        mask=np.asarray(mask)
        if mask.shape!=(h,w):
            return []
        area=np.count_nonzero(mask)
        if area and area<=.45*w*h:
            by_mask.append((area,[float(np.count_nonzero(mask[uv[:,1],uv[:,0]]))/len(uv)
                                  for _,uv,*_ in rows]))
    pairs=[]
    for i,j in combinations(range(len(rows)),2):
        a,p,l,u=rows[i]; b,q,v,t=rows[j]
        # Restrict to touching / nearby 2D footprints; actual 3D contact is
        # checked later by the estimator, not inferred from this statistic.
        gap=np.maximum(0,np.maximum(l,v)-np.minimum(u,t))
        if np.linalg.norm(gap)>.10*min(h,w):
            continue
        union_box=float(np.prod(np.maximum(u,t)-np.minimum(l,v)+1))
        bound_a=float(np.prod(u-l+1)); bound_b=float(np.prod(t-v+1))
        joint=separate_a=separate_b=False
        for area,frac in by_mask:
            ca,cb=frac[i],frac[j]
            if min(ca,cb)>=.75 and area <= 1.6*union_box:
                # A furniture-sized enclosing mask spanning a whole group of
                # books is context, not corroboration for any one pair.
                if not any(frac[k]>=.6 and len(rows[k][1])>=.3*min(len(p),len(q))
                           for k in range(len(rows)) if k not in (i,j)):
                    joint=True
            separate_a |= ca>=.75 and cb<.12 and area<=1.6*bound_a
            separate_b |= cb>=.75 and ca<.12 and area<=1.6*bound_b
        # Two component masks can coexist with a better, compact enclosing
        # mask; that is the common part/whole case. A larger contextual mask
        # is ambiguous and never supplies affirmative pair evidence.
        size_a,size_b=u-l+1,t-v+1
        box_overlap=np.prod(np.maximum(0,np.minimum(u,t)-np.maximum(l,v)+1))
        peer_shapes=(np.min(np.minimum(size_a,size_b)/np.maximum(size_a,size_b))>=.65 and
                     box_overlap<.25*min(bound_a,bound_b))
        # Two similarly sized, side-by-side separately segmented peers, e.g.
        # books, can also have a higher-level mask for the whole row.
        separate=separate_a and separate_b and (not joint or peer_shapes)
        joint=joint and not separate
        if joint or separate:
            pairs.append(dict(local_ids=[a,b],joint=bool(joint),separate=bool(separate)))
    # Don't silently discard potential contradictions to make a frame fit.
    return pairs if len(pairs)<=64 else []


def _node(raw):
    # Space bounded evenly across a source track, not just its parked tail.
    obs = list(raw.values())
    keep = _sample(np.arange(len(obs)), POLICY['history'])
    views = []
    for i in keep:
        row = obs[i]
        vecs = row['vectors']
        if len({v.shape for v in vecs}) > 1:
            continue
        p = _sample(np.concatenate(row['clouds']), POLICY['points'])
        if len(p) < POLICY['min_points']:
            continue
        views.append(dict(id=row['id'], stamp=row['stamp'], pose=row['pose'], pts=p,
                          sids=row['sids'],mask_pairs=row['mask_pairs'],
                          center=np.median(p,axis=0), dino=_normal(np.mean(vecs,axis=0)) if vecs else None))
    if len(views)<2 or not any(_views(a,b) for a,b in combinations(views,2)):
        return None
    cloud = np.concatenate([v['pts'] for v in views])
    center=np.median(cloud,axis=0)
    _,_,axes=np.linalg.svd(cloud-center,full_matrices=False)
    local=(cloud-center)@axes.T
    low,high=np.percentile(local,[5,95],axis=0)
    shape=np.sort(high-low)
    if shape[-1] > POLICY['max_edge_m'] or shape[-1] < POLICY['min_span']:
        return None
    bounds=np.percentile(cloud,[5,95],axis=0)
    vecs=[v['dino'] for v in views if v['dino'] is not None]
    descriptor=_normal(np.mean(vecs,axis=0)) if vecs and len({v.shape for v in vecs})==1 else None
    return dict(views=views,center=center,dino=descriptor,extent=shape,bounds=bounds)


def _near(a,b):
    return np.linalg.norm(a['center']-b['center'])<=POLICY['coarse_distance'] and not np.any(
        np.maximum(a['bounds'][0],b['bounds'][0])-np.minimum(a['bounds'][1],b['bounds'][1])>.13)


def _contact(a,b):
    # Reciprocal nontrivial patch (not just a closest point or touching AABBs).
    # Count unique supported samples, in metres in the capture-time local frame.
    p,q=a['pts'],b['pts']
    delta=p[:,None,:]-q[None,:,:]
    near=np.einsum('ijk,ijk->ij',delta,delta)<POLICY['radius']**2
    u,v=near.any(axis=1),near.any(axis=0)
    if min(u.sum(),v.sum())<4:
        return 0.
    lo,hi=sorted((u.mean(),v.mean()))
    if lo<.16 or hi<.52:
        return 0.
    # A separating axis between similar-sized side-by-side book covers or
    # stacked boxes can yield lots of near points along their shared edge.
    # A part-to-whole witness needs measured support *inside* the other's
    # footprint, not just along its boundary. Use the centroid separation
    # axis; unlike world XY boxes this is invariant to orientation of a shelf.
    d=a['center']-b['center']
    length=np.linalg.norm(d)
    if length>.045:
        direction=d/length
        ap,bp=np.percentile(p@direction,[10,90]),np.percentile(q@direction,[10,90])
        width=min(ap[1]-ap[0],bp[1]-bp[0])
        if width<.018 or min(ap[1],bp[1])-max(ap[0],bp[0]) < max(.012,.20*width):
            return 0.
    return float(.55*hi+.45*lo)


def _covisible(a,b):
    by_id={v['id']:v for v in b['views']}
    return [(v,by_id[v['id']]) for v in a['views'] if v['id'] in by_id]


def _mask_vote(a,b):
    positive=[]
    for va,vb in _covisible(a,b):
        jointly_segmented=False
        for s1 in va['sids']:
            for s2 in vb['sids']:
                item=va['mask_pairs'].get(tuple(sorted((s1,s2))))
                if item is None:
                    continue
                if item.get('separate'):
                    return False
                if item.get('joint'):
                    jointly_segmented=True
        if jointly_segmented:
            x,y=va['dino'],vb['dino']
            if x is None or y is None or x.shape!=y.shape or x@y < POLICY['min_dino']:
                continue
            # Both gates must hold on the *same* two captures. Don't combine
            # an unrelated nearby 3-D observation with two distant masks.
            delta=va['pts'][:,None,:]-vb['pts'][None,:,:]
            d2=np.einsum('ijk,ijk->ij',delta,delta)
            if min((d2.min(axis=i)<.12**2).sum() for i in (0,1))>=4:
                positive.append(va)
    return True if any(_views(x,y) for x,y in combinations(positive,2)) else None


def _pair(a,b,mode,requests=None):
    if not _near(a,b):
        return None
    da,db=a['dino'],b['dino']
    sim=float(da@db) if da is not None and db is not None and da.shape==db.shape else None
    if mode!='geometry' and (sim is None or sim<POLICY['min_dino']):
        return None
    if requests is not None:
        joint=_covisible(a,b)
        if len(joint)>=2:
            joint.sort(key=lambda t:(-min(len(t[0]['pts']),len(t[1]['pts'])), t[0]['id']))
            chosen=[joint[0]]
            for va,vb in joint[1:]:
                if all(_views(va,old) for old,_ in chosen):
                    chosen.append((va,vb))
                if len(chosen)==3:break
            if len(chosen)>=2:
                for va,vb in chosen:
                    requests[va['id']].update(tuple(sorted((x,y))) for x in va['sids'] for y in vb['sids'])
        return None
    if mode=='dino':
        return float(sim),dict(dino=sim)
    # Broad planar components like walls/floors/support faces may touch many
    # real objects. Don't use a large thin component to collect children.
    if any(n['extent'][0]<.045 and n['extent'][1]>.60 and n['extent'][-1]>1. for n in (a,b)):
        return None
    mask=_mask_vote(a,b) if mode=='guarded' else None
    if mask is False:
        return None
    if mask is True:
        # A compact enclosing instance mask can support different non-overlapping
        # sub-surfaces, unlike a duplicate-track patch test. Still demand metric
        # contact (no overlaid objects far apart in depth).
        return .55*sim+.45,dict(dino=sim,multiview_joint_mask=True)
    witnesses=[]
    for va in a['views']:
        for vb in b['views']:
            if np.linalg.norm(va['center']-vb['center'])>POLICY['coarse_distance']:
                continue
            if mode!='geometry':
                x,y=va['dino'],vb['dino']
                if x is None or y is None or x.shape!=y.shape or x@y < POLICY['min_dino']:
                    continue
            overlap=_contact(va,vb)
            if overlap>0:
                witnesses.append((overlap,va,vb))
    witnesses.sort(key=lambda t:-t[0])
    best=0.
    for i,(c,ax,bx) in enumerate(witnesses):
        if any(_views(ax,ay) and _views(bx,by) for _,ay,by in witnesses[:i]):
            best=c
            break
    if not best:
        return None
    return ((best if mode=='geometry' else .5*sim+.5*best),
            dict(dino=sim,contact=best,capture_pairs=len(witnesses)))


def part_group_report(frames, memberships=None, *, mode='guarded', _requests=None):
    """Return additive overrides plus bounded diagnostics. No graph mutation.

    Nodes are either mature raw entity IDs or never-assigned raw segment IDs.
    Must have at least one real born entity to join. One disjoint pair per
    node, reciprocal preference with an ambiguity margin, no transitive joins.
    A changed source ID on a segment is a continuity conflict, not evidence.
    """
    if mode not in ('guarded','dino','geometry'):
        raise ValueError('Unknown part evidence mode')
    memberships=memberships or {}
    sources=defaultdict(list)
    for f in frames:
        sources[f['robot_id'],f['session_id'],f['feature_space_id']].append(f)
    extra, decisions={},[]
    for (robot,session,space),seq in sorted(sources.items()):
        raw=defaultdict(dict); keys=defaultdict(list); assigned=defaultdict(set)
        separated=set()
        for f in seq:
            for s in f['surfaces']:
                sid=str(s['local_id']); eid=memberships.get((f['id'],sid),s['entity_id'])
                if eid is not None:
                    assigned[sid].add(str(eid))
        for f in sorted(seq,key=lambda v:(v['stamp_ns'],v['id'])):
            mask_pairs={tuple(sorted(map(str,item['local_ids']))):item for item in f.get('part_mask_pairs',())}
            frame_groups={}
            for s in f['surfaces']:
                sid=str(s['local_id']); key=f['id'],sid
                eid=memberships.get(key,s['entity_id'])
                if len(assigned[sid])>1 or (eid is None and assigned[sid]):
                    continue
                group=('entity',str(eid)) if eid is not None else ('segment',sid)
                frame_groups[sid]=group
                keys[group].append(key)
                if s['quality']<.3:
                    continue
                p=np.asarray(s['points_camera'],np.float32)
                if len(p)<POLICY['min_points'] or not np.isfinite(p).all():
                    continue
                pose=np.asarray(f['T_local_camera'])
                p=_sample(p,POLICY['points'])@pose[:3,:3].T+pose[:3,3]
                row=raw[group].setdefault(f['id'],dict(id=f['id'],stamp=f['stamp_ns'],pose=pose,clouds=[],vectors=[],sids=set(),mask_pairs=mask_pairs))
                row['sids'].add(sid)
                row['clouds'].append(p)
                v=_normal(s.get('dino'))
                if v is not None:
                    row['vectors'].append(v)
            # Don't forget a separation just because this frame isn't one
            # of the bounded, uniformly sampled positive witness captures.
            for (a,b),vote in mask_pairs.items():
                if vote.get('separate') and a in frame_groups and b in frame_groups:
                    separated.add(tuple(sorted((frame_groups[a],frame_groups[b]))))
        ranked=sorted(raw,key=lambda k:(-len(raw[k]),k))
        # An overflowing source is ambiguous: don't assign while omitting
        # viable competitors just to stay within budget.
        if sum(len(raw[k])>=2 for k in ranked)>POLICY['max_tracks']:
            continue
        nodes={}
        for k in ranked[:POLICY['max_tracks']]:
            n=_node(raw[k])
            if n is not None:
                nodes[k]=n
        edges={}; choices=defaultdict(list)
        for x,y in combinations(sorted(nodes),2):
            if x[0]==y[0]=='segment':
                continue
            if mode=='guarded' and (x,y) in separated:
                continue
            test=_pair(nodes[x],nodes[y],mode,_requests)
            if test is None:
                continue
            score,detail=test
            choices[x].append((score,y)); choices[y].append((score,x))
            edges[x,y]=detail
        best={}
        for k,hits in choices.items():
            hits.sort(key=lambda r:(-r[0],r[1]))
            if len(hits)==1 or hits[0][0]-hits[1][0]>=POLICY['ambiguity']:
                best[k]=hits[0][1]
        for (x,y),detail in edges.items():
            if best.get(x)!=y or best.get(y)!=x:
                continue
            # Anchor to the oldest actual entity ID, never name an invented
            # object. String IDs need not be integers in custom datasets.
            root=min((x,y),key=lambda k:(k[0]!='entity',min(o['stamp'] for o in raw[k].values()),k))
            child=x if root==y else y
            for key in keys[child]:
                extra[key]=root[1]
            decisions.append(dict(robot_id=robot,session_id=session,parent=root[1],child_kind=child[0],
                                  child_id=child[1],**detail))
    return extra,dict(mode=mode,pairs=decisions)


def part_groups(frames, memberships=None, *, mode='guarded'):
    return part_group_report(frames,memberships,mode=mode)[0]


def part_mask_requests(frames, memberships=None):
    """Offline replay inference only on co-visible DINO-retrieved candidates.

    Live records measure all bounded surface mask relations using the masks
    already computed. Replaying older recordings can restrict extra inference
    to the frames that can actually corroborate a current candidate. At most
    three geometrically distinct mask views per pair. No truth input.
    """
    requests=defaultdict(set)
    part_group_report(frames,memberships,mode='guarded',_requests=requests)
    return dict(requests)

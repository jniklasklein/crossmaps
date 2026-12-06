"""A bounded on-demand measurement of support, not a shape/occupancy estimate."""
from collections import defaultdict
from itertools import combinations
from math import dist

import numpy as np

from collab_geometry import transform


SCAN = 64                    # metadata only, per endpoint
VIEWS = 12                   # selected captures per endpoint
POINTS = 192                 # each of target / all other confirmed owners per capture
CELL = .04                   # no interpolation to neighboring cells
GAP = .025                   # same-cell measured hits still have to be this close
BASELINE = .15               # actual optical-center separation, no parked echo
EXPORT_POINTS = 512          # representative measured hits, never voxel centers


def _geometry(points):
    available={s:len(xs) for s,xs in enumerate(points) if xs}
    quota=available.copy()
    if sum(available.values())>EXPORT_POINTS:
        left=EXPORT_POINTS-len(available)
        remaining=sum(n-1 for n in available.values())
        quota={s:1+left*(n-1)//remaining for s,n in available.items()}
        order=sorted(available,key=lambda s:(-(left*(available[s]-1)%remaining),s))
        for s in order[:EXPORT_POINTS-sum(quota.values())]:quota[s]+=1
    return dict(frame='shared_world', units='m', limit=EXPORT_POINTS, points=[
        [*(round(float(x),6) for x in p),s]
        for s,n in quota.items() for p in _sample(sorted(points[s]),n)])


def _sample(seq, limit):
    if len(seq)<=limit:return list(seq)
    return [seq[k] for k in np.linspace(0,len(seq)-1,limit,dtype=int)]


def _take(parts,limit):
    # Select evenly across the concatenated index space, without copying a
    # whole bank of potentially large point arrays before applying its cap.
    ends=np.cumsum([len(p) for _,p in parts])
    if not len(ends) or not ends[-1]:return
    idx=np.linspace(0,ends[-1]-1,min(limit,ends[-1]),dtype=int)
    part=np.searchsorted(ends,idx,side='right')
    for i in np.unique(part):
        who,src=parts[i]; local=idx[part==i]-(ends[i-1] if i else 0)
        yield who,np.asarray(src)[local]


def _agree(a,b):
    # Distances within the same world voxel are Euclidean, not box overlap.
    return dist(a[0],b[0])<=GAP


def _independent(a,b):
    return a[3]!=b[3] and dist(a[1],b[1])>=BASELINE and _agree(a,b)


def inspect_boundary(backend,link,group,make_id):
    # Keyed by immutable source session and local owner. Only other already
    # grouped cross-rover identities can compete. Local/unknown ≠ negative.
    target=group['id']; sources={}; owners=defaultdict(dict)
    for g in backend._entity_cache:
        if len(g['members'])<2:continue
        for m in g['members']:
            key=(m['robot_id'],m['session_id'])
            owners[key][m['local_id']]=g['id']
            if m['id'] in link['members']:sources[key]=m['local_id']
    if len(sources)!=2 or len({k[0] for k in sources})!=2:return None
    cells=defaultdict(lambda:defaultdict(list)); coverage={}
    claimed_samples=rival_samples=0
    inferred=getattr(backend,'inferred_memberships',{})
    for key,local in sorted(sources.items()):
        robot,session=key
        session_row=backend.sessions.get(make_id('source',robot,session),{})
        ids=session_row.get('keyframe_ids',())
        scan=set(_sample(ids,SCAN-8))
        # Include the link's own retained witnesses even in very long sessions.
        scan.update(_sample(sorted(set(ids).intersection(link.get('witnesses',()))),8))
        kept=[]; spots=[]
        stats=coverage[robot]=dict(retained=len(ids),scanned=len(scan),aligned=0,
                                   owner_captures=0,selected=0,owner_points_available=0,
                                   owner_points_sampled=0,other_points_sampled=0)
        for fid in ids:
            if fid not in scan:continue
            f=backend.keyframes.get(fid)
            if not f or (f.get('robot_id'),f.get('session_id'))!=key:continue
            sub=backend.submaps.get(f.get('submap_id'))
            if not sub or not sub.get('aligned') or f.get('T_submap_camera') is None:continue
            stats['aligned']+=1
            pos=[];neg=[]
            for s in f.get('surfaces',())[:256]:
                if s.get('quality',0.)<.3:continue
                eid=s.get('entity_id')
                if eid is None:eid=inferred.get((fid,str(s['local_id'])))
                owner=owners[key].get(eid)
                if owner is None:continue
                p=s.get('points_camera')
                if p is None or not len(p):continue
                (pos if eid==local else neg).append((owner,p))
            if pos:
                kept.append((f,sub,pos,neg))
                stats['owner_points_available']+=sum(len(p) for _,p in pos)
            elif neg:
                spots.append((f,sub,pos,neg))
        stats['owner_captures']=len(kept)
        chosen=_sample(kept,VIEWS)
        # When target views are sparse, spare slots can still reveal competing
        # measured surfaces; an empty space / missing mask is never a vote.
        if len(chosen)<VIEWS:chosen+=_sample(spots,VIEWS-len(chosen))
        for f,sub,pos,neg in chosen:
            mat=np.asarray(sub['T_world_submap'])@np.asarray(f['T_submap_camera'])
            if mat.shape!=(4,4) or not np.isfinite(mat).all():continue
            origin=tuple(mat[:3,3]); stats['selected']+=1
            for parts,is_target in ((pos,True),(neg,False)):
                seen=set()
                for who,raw in _take(parts,POINTS):
                    if raw.ndim!=2 or raw.shape[1]!=3:continue
                    raw=raw[np.isfinite(raw).all(axis=1)&(raw[:,2]>0)]
                    xyz=transform(raw,mat)
                    xyz=xyz[(np.abs(xyz)<1e5).all(axis=1)]
                    k='owner_points_sampled' if is_target else 'other_points_sampled'
                    stats[k]+=len(xyz)
                    keys=np.floor(xyz/CELL).astype(np.int64)
                    for ijk,x in zip(keys,xyz):
                        cell=tuple(ijk)
                        if (cell,who) in seen:continue
                        seen.add((cell,who))
                        cells[cell][who].append((tuple(x),origin,robot,f['id']))
        claimed_samples+=stats['owner_points_sampled'];rival_samples+=stats['other_points_sampled']
    samples=[[],[],[],[]]  # tentative, independent on one rover, bilateral, disputed
    for row in cells.values():
        support=row.get(target,[])
        if not support:continue
        # No competing owner is declared correct; withhold corroboration only
        # when two distinct views of the SAME other active ID both touch target.
        conflict=next((t[0] for who,other in row.items() if who!=target for a,b in combinations(other,2)
                       if _independent(a,b) for t in support if _agree(t,a) and _agree(t,b)),None)
        if conflict is not None:
            samples[3].append(conflict)
            continue
        code=0; point=support[0][0]
        for a,b in combinations(support,2):
            if _independent(a,b):
                if a[2]!=b[2]:
                    code=2; point=a[0]
                    break
                code=1; point=a[0]
        samples[code].append(point)
    tentative,single_source,bilateral,disputed=map(len,samples)
    n=tentative+single_source+bilateral+disputed
    return dict(kind='sparse_current_owner_support_v1',revision=int(backend.revision),
                cell_m=CELL,max_hit_gap_m=GAP,min_camera_baseline_m=BASELINE,
                cells=n,corroborated=bilateral+single_source,bilateral=bilateral,
                single_source=single_source,tentative=tentative,disputed=disputed,
                support_points=claimed_samples,other_points=rival_samples,coverage=coverage,geometry=_geometry(samples))

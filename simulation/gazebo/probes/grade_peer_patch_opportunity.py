"""GT-only post-hoc peer opportunity audit of *additional* local recall surfaces.

Does the other camera see that physical instance? The same patch? Does an
already exported peer owner actually measure that patch? These are distinct.
World camera poses/labels here are an evaluation oracle, never matcher inputs.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np
from preassign_shared import clip_order
from score_entities import POLICY, classify, uid


def oracle(points,K,depth,labels,stride,*,own):
    """Return GT IDs at measured-depth-supported sites; never clamp into object."""
    ids=np.full(len(points),-1,dtype=int); p=np.asarray(points)
    ix=np.flatnonzero(np.isfinite(p).all(axis=1)&(p[:,2]>.18))
    if not len(ix):return ids
    z=p[ix,2]; uv=p[ix,:2]/z[:,None]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]]
    ok=((uv>=-.49)&(uv<np.array(depth.shape[::-1])-.5)).all(axis=1)
    ix,z=ix[ok],z[ok];u,v=np.rint(uv[ok]).astype(int).T
    x0,x1,y0,y1=u//stride,(u+stride-1)//stride,v//stride,(v+stride-1)//stride
    ok=(x1<labels.shape[1])&(y1<labels.shape[0])
    ix,z,u,v,x0,x1,y0,y1=(x[ok] for x in (ix,z,u,v,x0,x1,y0,y1))
    picked=labels[y0,x0];tol=.025+.01*z
    valid=(picked>=0)&(np.abs(depth[v,u]-z)<=(.005 if own else tol))
    for y,x in ((y0,x0),(y1,x0),(y0,x1),(y1,x1)):
        valid&=(labels[y,x]==picked)&(np.abs(depth[y*stride,x*stride]-z)<=tol)
    ids[ix[valid]]=picked[valid]
    return ids


def named(ids):
    return classify(Counter(map(int,ids[ids>=0])),len(ids))[0]


def overlap(hits,n):return hits>=max(6,.25*n)


def run(clip,base,treat,shared):
    manifest=json.loads((clip/'manifest.json').read_bytes()); digest=hashlib.sha256((clip/'manifest.json').read_bytes()).hexdigest()
    scored=json.loads(shared.read_bytes())
    if scored['clip_manifest_sha256']!=digest:raise ValueError('Different source clip')
    names={int(k):v for k,v in manifest['evaluation']['instances'].items()};stride=manifest['evaluation']['stride']
    kept=set(scored['retained_capture_ids']);queries=[];schedule=clip_order(manifest)
    for stamp,r,p in schedule:
        with (np.load(base/'shared_inputs'/p,allow_pickle=False) as a,np.load(treat/'shared_inputs'/p,allow_pickle=False) as b):
            ma,mb=(json.loads(f['metadata'].item()) for f in (a,b))
            if ma['sensor_sha256']!=mb['sensor_sha256']: raise ValueError('Unpaired exposures')
            old={x['local_id'] for x in ma['surfaces']}
            extra=[(i,x) for i,x in enumerate(mb['surfaces']) if x['local_id'] not in old and str(x['entity_id']).startswith('mask:part:contrast:')]
            if not extra:continue
            with np.load(clip/p, allow_pickle=False) as s,np.load(clip/'evaluation'/p,allow_pickle=False) as g:
                depth=s['depth'];K=s['K'];T=g['T_world_camera'];gt=g['labels']
                for i,x in extra:
                    pts=b[f's{i}_points_camera']; ids=oracle(pts,K,depth,gt,stride,own=True);n=named(ids)
                    if n not in names or n==0: continue
                    xyz=pts[ids==n]@T[:3,:3].T+T[:3,3]
                    saved=uid('keyframe',r,mb['session_id'],mb['seq']) in kept
                    queries.append(dict(label=n,robot=r,stamp=stamp,xyz=xyz,source_retained=saved,first={}))
    for stamp,r,p in schedule:
        peers=[q for q in queries if q['robot']!=r]
        if not peers:continue
        with np.load(clip/'evaluation'/p,allow_pickle=False) as g:
            gt=g['labels'];T=g['T_world_camera']
        ids,counts=np.unique(gt[gt>0],return_counts=True)
        visible={int(n) for n,c in zip(ids,counts) if c>=POLICY['min_visible_fraction']*gt.size}
        peers=[q for q in peers if q['label'] in visible]
        if not peers:continue
        with np.load(clip/p,allow_pickle=False) as s,np.load(base/'shared_inputs'/p,allow_pickle=False) as a:
            depth=s['depth'];K=s['K'];ma=json.loads(a['metadata'].item());peer={}
            if ma['integration_allowed']:
                relevant={q['label'] for q in peers}
                for i,row in enumerate(ma['surfaces']):
                    if row.get('entity_id') is None or f's{i}_points_camera' not in a:continue
                    pts=a[f's{i}_points_camera'];seg=oracle(pts,K,depth,gt,stride,own=True);n=named(seg)
                    if n in relevant:peer.setdefault(n,[]).append(pts[seg==n])
            saved=uid('keyframe',r,ma['session_id'],ma['seq']) in kept
            for q in peers:
                first=q['first']; n=q['label']; point_cam=(q['xyz']-T[:3,3])@T[:3,:3]
                first.setdefault('same_object_visible',stamp)
                if n in peer:
                    first.setdefault('peer_has_named_surface_on_object',stamp)
                    if saved:first.setdefault('retained_peer_has_named_surface_on_object',stamp)
                here=oracle(point_cam,K,depth,gt,stride,own=False)==n
                if not overlap(int(here.sum()),len(here)):continue
                first.setdefault('same_patch_visible_in_depth',stamp)
                if saved:first.setdefault('same_patch_visible_in_retained_peer_depth',stamp)
                for points in peer.get(n,()):
                    d2=np.min(np.sum((point_cam[here,None,:]-points[None,:,:])**2,axis=2),axis=1)
                    if overlap(int((d2<=.04**2).sum()),len(here)):
                        first.setdefault('one_named_peer_surface_measures_patch',stamp)
                        if saved:first.setdefault('one_named_retained_peer_surface_measures_patch',stamp)
                        break
    fields=('same_object_visible','peer_has_named_surface_on_object','retained_peer_has_named_surface_on_object',
            'same_patch_visible_in_depth','same_patch_visible_in_retained_peer_depth','one_named_peer_surface_measures_patch',
            'one_named_retained_peer_surface_measures_patch')
    def summary(qs):
        return dict(rows=len(qs),ever={k:sum(k in q['first'] for q in qs) for k in fields},
                    at_or_before_source={k:sum(k in q['first'] and q['first'][k]<=q['stamp'] for q in qs) for k in fields})
    objects=defaultdict(list)
    for q in queries:objects[names[q['label']]].append(q)
    return dict(manifest_sha256=digest,peer_source='original paired-only contrast measurements',unit='additional named source part observations',
        overlap='At least 25% and >=6 GT-named source samples, unoccluded and same GT instance in peer depth. Named peer surface additionally needs one majority-named peer footprint within 4cm of those samples.',
        causal='At or before source capture includes both synchronized cameras at that stamp; not an ingestion order replay.',
        all=summary(queries),on_retained_source_capture=summary([q for q in queries if q['source_retained']]),
        by_object={n:summary(qs) for n,qs in sorted(objects.items())})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('clip','base_contrast','recall','shared_score','out'):p.add_argument(name,type=Path)
    args=p.parse_args()
    d=run(args.clip,args.base_contrast,args.recall,args.shared_score)
    with args.out.open('x') as out:json.dump(d,out,indent=2,allow_nan=False)

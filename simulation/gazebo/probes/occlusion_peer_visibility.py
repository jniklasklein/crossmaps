"""Shadow bilateral matching when some parent samples are hidden from a peer.

Keep valid but unmatched foreground in the denominator; don't report a high
score from a handful of pixels. Only nearer *measured* occluders can excuse a
sample. Outputs witness statistics, not a live shared ID or a pose factor.
"""
import cv2
import numpy as np
from collab_object_certificates import _photo_distance,_sim
from itertools import combinations
from collections import defaultdict
from collab_object_certificates import _observation
from collab_registered_links import vacated
from collab_wall_tracks import _registered_sessions


def visible_match(a,b):
    app=_sim(a['dino'],b['dino'])
    if app<0:app=_sim(a['mem'],b['mem'])
    if app<.78 or np.linalg.norm(a['center']-b['center'])>.14:return None
    radius=float(np.clip(.015+.095*min(a['extent'],b['extent']),.025,.05))
    fractions=[];hits=[];occ=[];res=[]
    for src,dst in ((a,b),(b,a)):
        pts=src['pts']; p=(pts-dst['pose'][:3,3])@dst['pose'][:3,:3]
        k=dst['frame']['K'];z=p[:,2];depth=dst['frame']['depth'];h,w=depth.shape
        x,y=np.rint(p[:,:2]/np.maximum(z,.1)[:,None]*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]).astype(int).T
        ok=(z>.12)&(x>=0)&(x<w)&(y>=0)&(y<h)
        idx=np.flatnonzero(ok);d=depth[y[ok],x[ok]]
        near=idx[np.isfinite(d)&(d>.12)&(d<z[idx]-.055)]
        denom=len(pts)-len(near)  # out-of-view and unknown depth do NOT excuse evidence
        ds,nn=cv2.batchDistance(pts,dst['pts'],cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)
        valid=(np.isfinite(d)&(np.abs(d-z[idx])<.045)&(ds[idx,0]<radius**2)
               &(_photo_distance(src['cols'][idx],dst['cols'][nn[idx,0]])<20)
               &(_photo_distance(src['cols'][idx],dst['frame']['rgb'][y[ok],x[ok]])<20))
        kept=idx[valid];count=len(kept)
        if count<6 or count<.30*len(pts) or count<.50*denom:return None
        sv=np.linalg.svd(pts[kept]-pts[kept].mean(0),compute_uv=False)/np.sqrt(count)
        if sv[1]<.009:return None
        fractions.append(count/denom);hits.append(count);occ.append(len(near));res.append(float(np.median(ds[kept,0])**.5))
    return dict(score=round(float(.40*min(fractions)+.18*max(fractions)+.20*app+.22*(1-max(res)/radius)),3),
        visible_fractions=np.round(fractions,2).tolist(),hits=hits,excused_nearer_pixels=occ,
        dino=round(float(app),3),seq=[a['frame']['seq'],b['frame']['seq']],frames=[a['fid'],b['fid']])


def certified_parent_edges(arm,entities,occupied,parents,debug):
    """Research arm: allow one parent *view* of a separately corroborated split
    object, but still require two independently changed, directly owned peer
    measurements. Any strong rival, stale alignment, covering claim, or
    subsequent measured free space vetoes the pair. Not wired into live runs.
    """
    registered=_registered_sessions(arm)
    obs=defaultdict(list);scores=defaultdict(dict);candidates=[];output=[]
    parent_keys=[k for k,e in entities.items() if e['local_id'] in parents and k not in occupied]
    if not parent_keys or not registered:return []
    for k,e in entities.items():
        if e['local_id'].startswith(('floor:','wall:')):continue
        for fid in e['frames']:
            f=arm.keyframes[fid];sm=arm.submaps[f['submap_id']]
            if not sm['aligned'] or arm.robots.get(f['robot_id'])!=f['source_id']:continue
            ss=[s for s in f['surfaces'] if s['entity_id']==e['local_id']]
            o=_observation(f,k,ss,sm['T_world_submap']@f['T_submap_camera'],min_extent=.045)
            if o and o['extent']<.70:obs[k].append(o)
    tested=0
    for k in parent_keys:
        for j in obs:
            if entities[j]['robot_id']==entities[k]['robot_id'] or entities[j]['feature_space_id']!=entities[k]['feature_space_id']:continue
            if not obs[k] or not obs[j]:continue
            if tuple(sorted((obs[k][0]['frame']['source_id'],obs[j][0]['frame']['source_id']))) not in registered:continue
            matches=[]
            for a in obs[k]:
                for b in obs[j]:
                    if np.linalg.norm(a['center']-b['center'])>.14:continue
                    tested+=1
                    if tested>1400:return []
                    w=visible_match(a,b)
                    if w:matches.append((w,a,b))
            if not matches:continue
            pair=tuple(sorted((k,j)));quality=max(w['score'] for w,_,_ in matches)
            for u in pair:scores[u][pair]=quality
            if j in occupied or not entities[j]['local_id'].startswith('mask:part:') or j in parent_keys:continue
            valid=[(x,y) for x,y in combinations(matches,2) if x[2]['frame']['stamp_ns']!=y[2]['frame']['stamp_ns']
                   and arm._distinct_views(x[2]['frame'],y[2]['frame'])]
            if valid:
                x,y=max(valid,key=lambda v:min(v[0][0]['score'],v[1][0]['score']))
                candidates.append((min(x[0]['score'],y[0]['score']),pair,k,j,x,y))
    claimed=set(occupied)
    def claimed_geometry(k):
        contacts=[]
        for j in claimed:
            if j not in entities or entities[j]['robot_id']!=entities[k]['robot_id']:continue
            pts=np.ascontiguousarray(entities[j]['points'],np.float32)
            if not len(pts):continue
            low,high=pts.min(0),pts.max(0)
            for a in obs[k]:
                if np.linalg.norm(np.maximum(0,np.maximum(low,a['min'])-np.minimum(high,a['max'])))>.04:continue
                ds=cv2.batchDistance(a['pts'],pts,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
                fraction=float(np.mean(ds<.035**2))
                if fraction>=.47:
                    contacts.append(dict(owner=entities[j]['local_id'],member=j,robot=entities[j]['robot_id'],
                                         seq=a['frame']['seq'],coverage=round(fraction,3)))
        return contacts
    for quality,pair,k,j,x,y in sorted(candidates,key=lambda row:-row[0]):
        rival=max((v for u in pair for alt,v in scores[u].items() if alt!=pair),default=0.)
        contacts={entities[u]['local_id']:claimed_geometry(u) for u in pair}
        why=None
        if quality-rival<.09:why='competing owner'
        elif any(u in claimed or contacts[entities[u]['local_id']] for u in pair):why='occupied surface'
        elif any(vacated(o['pts'],sm['T_world_submap']@f['T_submap_camera'],f)
                 for u in pair for o in obs[u] for f in arm.keyframes.values()
                 if f['source_id']==o['frame']['source_id'] and f['stamp_ns']>o['frame']['stamp_ns']
                 and (sm:=arm.submaps[f['submap_id']])['aligned']):why='later free space'
        debug.append(dict(parent=entities[k]['local_id'],peer=entities[j]['local_id'],score=quality,rival=rival,veto=why,
                          occupied_contacts=contacts))
        if why:continue
        ss={u:{} for u in pair};ex=[]
        for w,a,b in (x,y):
            ordered=sorted((a,b),key=lambda o:o['uid'])
            ex.append(dict(frames=[o['fid'] for o in ordered],fine_overlap=min(w['visible_fractions']),dino=w['dino']))
            for o in ordered:ss[o['uid']][o['fid']]=o['segments']
        claimed.update(pair)
        output.append(dict(members=list(pair),dino=min(t['dino'] for t in ex),clip=None,
            overlap=min(t['fine_overlap'] for t in ex),confidence=quality,independently_corroborated=True,
            confirmation_method='experimental_occluded_parent',witnesses=sorted({k for t in ex for k in t['frames']}),
            capture_examples=ex,witness_surfaces=ss,capture_pairs=len(ex),best_capture_overlap=max(t['fine_overlap'] for t in ex)))
    return output

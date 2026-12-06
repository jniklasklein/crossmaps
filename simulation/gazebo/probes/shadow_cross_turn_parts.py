"""Offline-only exact-surface continuity across a sharp turn, not proximity merging.

Only compact source tracklets separated in time can be compared. Preserve
all original members; a two-member alias is applied to a shadow graph only.
No change to live thresholds, native owners, or shared-ID decisions.
"""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
import cv2
import numpy as np
from replay_part_links import load_inputs
from score_local_segmentation import replay_sources
from score_rendezvous_registration import terminal_backend
from replay_part_groups import graph
from score_recorded_shared_ids import summarize
from score_entities import load_cohort,BACKGROUND
from collab_patch_reacquisition import visible


def obs(f,s):
    xyz=s['points_camera']; p=f['T_local_camera']; k=f['K']
    uv=np.rint(xyz[:,:2]/xyz[:,2:]*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]).astype(int)
    good=((uv>=0)&(uv<f['depth'].shape[::-1])).all(1); x,y=uv[good].T
    if len(x)<8:return None
    lab=cv2.cvtColor(f['rgb'][y,x][None,...],cv2.COLOR_BGR2LAB)[0].astype(float)
    lp=np.ascontiguousarray(xyz@p[:3,:3].T+p[:3,3],np.float32)
    return f,lp,np.median(lp,axis=0),np.quantile(lab,[.25,.5,.75],axis=0),s['dino']


def capture_score(early,late):
    a,x,xc,c,da=early;b,y,yc,d,db=late
    if np.linalg.norm(xc-yc)>.075:return None
    chroma=np.linalg.norm((c-d)*[.5,1.,1.],axis=1)
    if max(chroma)>20:return None
    app=float(da@db)
    if app<.35:return None
    coverage=lambda p,q:float((cv2.batchDistance(p,q,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]<.030**2).mean())
    ca,cb=coverage(x,y),coverage(y,x)
    if min(ca,cb)<.65 or max(ca,cb)<.87:return None
    if any(visible(p,f['T_local_camera'],f['K'],f['depth'][::3,::3],3) is None for p,f in ((x,b),(y,a))):return None
    return .45*min(ca,cb)+.30*max(ca,cb)+.15*(1-min(max(chroma)/40,1))+.10*app


def propose(frames,distinct):
    bank=defaultdict(list);options=[];near=[]
    for f in frames:
        for s in f['surfaces']:
            if not str(s['entity_id']).startswith('mask:part:'):continue
            q=obs(f,s)
            if q is not None:bank[f['source_id'],s['entity_id']].append(q)
    for (src,ka),(peer,kb) in combinations(sorted(bank),2):
        if src!=peer:continue
        left=sorted(bank[src,ka],key=lambda q:q[0]['stamp_ns']);right=sorted(bank[src,kb],key=lambda q:q[0]['stamp_ns'])
        if len(left)<2 or len(right)<2:continue
        if right[0][0]['stamp_ns']<left[0][0]['stamp_ns']:left,right,ka,kb=right,left,kb,ka
        gap=right[0][0]['stamp_ns']-left[-1][0]['stamp_ns']
        if not 0<gap<=120e9 or np.linalg.norm(left[-1][2]-right[0][2])>.32:continue
        near.append((src,ka,kb));hits=[]
        # Require later confirmations at *different* views both of which
        # agree with at least one actual earlier measurement. The earlier
        # track may have had only parked repeats.
        for late in right[:6]:
            scores=[capture_score(q,late) for q in left[-6:] if distinct(q[0],late[0])]
            valid=[v for v in scores if v is not None]
            if valid:hits.append((late[0],max(valid)))
        values=[(min(a,c),f['seq'],g['seq']) for (f,a),(g,c) in combinations(hits,2) if distinct(f,g)]
        if values:
            score,f,g=max(values);options.append((score,src,ka,kb,f,g))
    selected=[]
    for score,src,ka,kb,f,g in options:
        if any(rs==src and bool({ka,kb}&{ra,rb}) and (ra,rb)!=(ka,kb) and r>=score-.07 for r,rs,ra,rb,_,_ in options):continue
        selected.append((src,ka,kb,f,g,score))
    return selected,near


def run(path):
    b,fs,_=load_inputs(path);fs=replay_sources(fs,{'boundaries','compact','reacquisition','floor'})
    selected,near=propose(fs,b._distinct_views)
    joins={(src,kb):ka for src,ka,kb,*_ in selected}
    shadow=[dict(f,surfaces=[dict(s,entity_id=joins.get((f['source_id'],s['entity_id']),s['entity_id']))
                             for s in f['surfaces']]) for f in fs]
    preds={}
    for tag,frames in [('control',fs),('shadow',shadow)]:
        arm=terminal_backend(b,frames,dict(b.config,structural_floor=True,compact_part_links=True,
                             object_rgbd_certificates=True,rendezvous_registration=True))
        arm._optimize();arm._update_entities()
        preds[tag]=graph(arm,path.name,tag),dict(arm.inferred_memberships)
    cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in fs})
    frame_source={f['id']:f['source_id'] for f in fs};by_owner=defaultdict(Counter)
    for r in cohort['rows']:
        if r['truth'] not in (None,BACKGROUND):by_owner[frame_source[r['frame']],r['raw_eid']][r['truth']]+=1
    def subject(src,eid):
        counts=by_owner[src,eid]
        return next(iter(counts)) if len(counts)==1 else None
    def labels(src,a,b):return [subject(src,a),subject(src,b)]
    control=[];details=[];judgments=Counter()
    for src,a,b in near:
        x,y=labels(src,a,b)
        if x and y and x!=y and all('terracotta_' in n or 'potting_crate' in n for n in (x,y)):
            control.append([src,a,b,x,y,(src,b) in joins and joins[src,b]==a])
    for src,a,b,first,second,score in selected:
        x,y=labels(src,a,b);judgments['unscored' if not x or not y else 'same' if x==y else 'wrong']+=1
        details.append(dict(source=src,members=[a,b],labels=[x,y],sequences=[first,second],score=round(score,3)))
    results={}
    for tag,(snap,ids) in preds.items():
        rows=cohort['rows']
        if tag=='shadow': rows=[dict(r,raw_eid=joins.get((frame_source[r['frame']],r['raw_eid']),r['raw_eid'])) for r in rows]
        s=summarize(dict(cohort,rows=rows),snap,ids,True)
        results[tag]={k:s[k] for k in ('furnishings','wrong_links','mixed_endpoint_links','unscored_links','effective_links')}
    return dict(run=path.name,captures=len(fs),nearby_tracks=len(near),joins=details,judgments=judgments,
                hard_negative_neighbors=control,results=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Choose a fresh path outside recordings')
    result=json.dumps(run(a.run),allow_nan=False,indent=2)
    if a.output:
        with a.output.open('x') as f:f.write(result+'\n')
    else:print(result)

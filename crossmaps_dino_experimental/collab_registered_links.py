"""Asymmetric object evidence for confirmed camera registrations.

The held rover supplies one usable capture, not two. The other must corroborate
from a different pose. These are reversible edges between measured local owners,
never an assignment to a nearby or unobserved segment.
"""
from collections import defaultdict

import cv2
import numpy as np

from collab_compact_links import _candidate, _match
from collab_object_certificates import _observation


def vacated(points, pose, frame):
    """Positive free-space contradiction; occlusion and missing depth say nothing."""
    p = (points - pose[:3, 3]) @ pose[:3, :3]
    p = p[np.isfinite(p).all(1) & (p[:, 2] > .15)]
    if len(p) < 9:
        return False
    k, depth = frame['K'], frame['depth']
    x,y = np.rint(p[:, :2] / p[:, 2:] * [k[0,0], k[1,1]] + [k[0,2], k[1,2]]).astype(int).T
    h,w = depth.shape
    inside = (x>=1) & (x<w-1) & (y>=1) & (y<h-1)
    x,y,z = x[inside], y[inside], p[inside,2]
    if len(x)<9 or np.ptp(x)<4 or np.ptp(y)<4:
        return False
    # Every pixel in a small neighborhood must show the farther surface:
    # a silhouette boundary or depth hole alone is not a disappearance.
    d = np.minimum.reduce([depth[y+j,x+i] for i,j in ((0,0),(1,0),(-1,0),(0,1),(0,-1))])
    behind = np.isfinite(d) & (d > z + .10 + .02*z)
    return bool(behind.sum() >= max(9,.75*len(points)) and
                len(np.unique(np.stack((x[behind],y[behind]),axis=1),axis=0))>=9)


def registered_certificates(backend, entities, occupied, pair_budget=1400):
    if type(pair_budget) is not int or not 0 <= pair_budget <= 2400:
        raise ValueError('invalid registered-view budget')
    if not pair_budget:
        return []
    loops=[e for e in backend.constraints.values() if e.get('kind')=='loop' and
           e.get('active') and e.get('state')=='accepted' and not e.get('operator_decision') and
           e.get('corroborations',0)>=2 and e.get('T_targetcamera_sourcecamera') is not None]
    if not loops:return []
    by_frame, by_uid, claimed_clouds = defaultdict(list), defaultdict(list), defaultdict(list)
    source_views=defaultdict(list)
    for f in backend.keyframes.values():
        sm=backend.submaps[f['submap_id']]
        if sm['aligned'] and backend.robots.get(f['robot_id'])==f['source_id']:
            source_views[f['source_id']].append((f,sm['T_world_submap']@f['T_submap_camera']))

    def claim(k):
        p=np.ascontiguousarray(entities[k]['points'],np.float32)
        if len(p):claimed_clouds[entities[k]['robot_id']].append((p.min(0),p.max(0),p))

    for k,e in entities.items():
        if k in occupied:
            claim(k)
            continue
        if e['local_id'].startswith('floor:'):continue
        for fid in e['frames'][:5]:
            f=backend.keyframes[fid];sub=backend.submaps[f['submap_id']]
            if not sub['aligned'] or backend.robots.get(f['robot_id'])!=f['source_id']:continue
            ss=[s for s in f['surfaces'] if s['entity_id']==e['local_id'] and s['quality']>=.3]
            o=_observation(f,k,ss,sub['T_world_submap']@f['T_submap_camera'])
            if o and o['extent']<=.70:
                o['tone']=np.median(o['cols'],axis=0);o['ss']=ss
                by_uid[k].append(o);by_frame[fid].append(o)
    def covered(k):
        for o in by_uid[k]:
            for lo,hi,p in claimed_clouds[entities[k]['robot_id']]:
                if np.linalg.norm(np.maximum(0,np.maximum(lo,o['min'])-np.minimum(hi,o['max'])))>.04:continue
                ds=cv2.batchDistance(o['pts'],p,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
                if (ds<.04**2).mean()>=.47:return True
        return False
    def strong(w):
        return w and w['overlap']>=.58 and max(w['coverages'])>=.70 and min(w['hits'])>=9 and w['dino']>=.81

    veto={k for k in by_uid if covered(k)}
    rivals=defaultdict(dict); support={}; used=0
    for edge in loops:
        fa,fb=edge['source_frame'],edge['target_frame']
        if not by_frame.get(fa) or not by_frame.get(fb):continue
        if backend.keyframes[fa]['robot_id']==backend.keyframes[fb]['robot_id']:continue
        for a in by_frame[fa]:
            for b in by_frame[fb]:
                u,v=a['uid'],b['uid']; pair=tuple(sorted((u,v)))
                if u in veto or v in veto or entities[u]['feature_space_id']!=entities[v]['feature_space_id']:continue
                if not any(entities[k]['local_id'].startswith('mask:') for k in pair) or not _candidate(a,b):continue
                # The actual measured transform for THESE two captures must
                # independently agree, not a factor elsewhere on the graph.
                direct=_observation(a['frame'],u,a['ss'],b['pose']@edge['T_targetcamera_sourcecamera'])
                if direct is None:continue
                direct['tone']=np.median(direct['cols'],axis=0)
                if not _candidate(direct,b):continue
                used+=2
                if used>pair_budget:return []
                w=_match(a,b); dw=_match(direct,b)
                if not strong(w) or not strong(dw):continue
                score=min(w['score'],dw['score'])
                for k in pair:rivals[k][pair]=max(rivals[k].get(pair,0),score)
                for fixed,first in ((a,b),(b,a)):
                    if len(by_uid[fixed['uid']])!=1:continue
                    for other in by_uid[first['uid']]:
                        if other['fid']==first['fid'] or other['frame']['stamp_ns']==first['frame']['stamp_ns']:continue
                        if not backend._distinct_views(first['frame'],other['frame']) or not _candidate(fixed,other):continue
                        used+=1
                        if used>pair_budget:return []
                        ow=_match(fixed,other)
                        if not strong(ow):continue
                        quality=min(score,ow['score'])
                        if pair not in support or quality>support[pair][0]:
                            support[pair]=(quality,[(w,a,b),(ow,fixed,other)],fixed,edge['id'])
    for pair in support:
        for k in pair:
            for rk,rows in by_uid.items():
                if rk in pair or rk in veto or entities[rk]['robot_id']==entities[k]['robot_id']:continue
                if entities[rk]['feature_space_id']!=entities[k]['feature_space_id']:continue
                rival=tuple(sorted((k,rk)))
                for o in by_uid[k]:
                    for r in rows:
                        if not _candidate(o,r):continue
                        used+=1
                        if used>pair_budget:return []
                        w=_match(o,r)
                        if w:rivals[k][rival]=max(rivals[k].get(rival,0),w['score'])
    claimed=set(occupied);results=[]
    for pair,(score,ws,fixed,factor) in sorted(support.items(),key=lambda row:(-row[1][0],row[0])):
        if claimed.intersection(pair) or any(covered(k) for k in pair):continue
        if any(score-max((s for p,s in rivals[k].items() if p!=pair),default=0)<.10 for k in pair):continue
        # A newer direct view through the same patch into empty space is
        # evidence against a static identity. Check both sources, including
        # frames that lacked an owner; never confuse an occluder with free space.
        if any(vacated(o['pts'],pose,f) for k in pair for o in by_uid[k]
               for f,pose in source_views[o['frame']['source_id']] if f['stamp_ns']>o['frame']['stamp_ns']):continue
        examples=[]; surfaces={k:{} for k in pair}
        for w,a,b in ws:
            aligned=sorted((a,b),key=lambda o:o['uid'])
            examples.append(dict(frames=[o['fid'] for o in aligned],fine_overlap=w['overlap'],dino=w['dino']))
            for o in aligned:surfaces[o['uid']][o['fid']]=o['segments']
        claimed.update(pair)
        for k in pair:claim(k)
        results.append(dict(members=list(pair),confidence=score,dino=min(w['dino'] for w,*_ in ws),clip=None,
             overlap=min(w['overlap'] for w,*_ in ws),independently_corroborated=True,
             confirmation_method='registered_held_view',direct_factor=factor,held_member=fixed['uid'],
             capture_pairs=2,best_capture_overlap=max(w['overlap'] for w,*_ in ws),
             capture_examples=examples,witness_surfaces=surfaces,
             witnesses=sorted({fid for row in examples for fid in row['frames']})))
    return results

"""Small foreground correspondence certificates for *existing* local IDs.

Do not treat pixels painted one colour as proof of an object. Eligible pairs
must include direct measured foreground support, preserve reciprocal capture
colour/depth, agree with compact source geometry across separate captures,
and win against alternatives on both rovers. Occupied or ambiguous targets
cannot contribute an additional shared ID.
"""
from collections import defaultdict
import numpy as np
import cv2

from collab_object_certificates import _independent_witness,_observation,_pixels,_photo_distance,_sim


def _candidate(a,b):
    radius=min(a['extent'],b['extent'])
    if np.linalg.norm(a['center']-b['center'])>.045+min(.13,.37*radius):return False
    if radius<.45*max(a['extent'],b['extent']):return False
    if np.linalg.norm(np.maximum(0,np.maximum(a['min'],b['min'])-np.minimum(a['max'],b['max'])))>.04:return False
    if _photo_distance(a['tone'][None],b['tone'][None])[0]>18:return False
    app=_sim(a['dino'],b['dino'])
    if app<0:app=_sim(a['mem'],b['mem'])
    return app>=.78


def _match(a,b):
    radius=np.clip(.021+.12*min(a['extent'],b['extent']),.030,.065)
    support=[];residual=[];hits=[]
    for l,r in ((a,b),(b,a)):
        pts=l['pts'];target=r['frame']
        ds,idx=cv2.batchDistance(pts,r['pts'],cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)
        near=ds[:,0]<radius*radius
        ok,pix=_pixels(pts,r['pose'],target['K'],target['depth'],target['rgb'],tolerance=.048)
        near&=ok&(_photo_distance(l['cols'],pix)<20)&(_photo_distance(l['cols'],r['cols'][idx[:,0]])<22)
        if near.sum()<6 or near.mean()<.38:return None
        q=pts[near];sv=np.linalg.svd(q-q.mean(0),compute_uv=False)/np.sqrt(len(q))
        if sv[1]<.011:return None
        support.append(float(near.mean()));hits.append(int(near.sum()))
        residual.append(float(np.sqrt(np.median(ds[:,0][near]))))
    app=_sim(a['dino'],b['dino'])
    if app<0:app=_sim(a['mem'],b['mem'])
    score=.43*min(support)+.18*max(support)+.18*app+.21*(1-max(residual)/radius)
    return dict(frames=[a['fid'],b['fid']],surface_ids=[a['segments'],b['segments']],overlap=min(support),
                coverages=support,dino=app,score=score,hits=hits,residual_m=max(residual))


def compact_certificates(backend,entities,occupied,pair_budget=1400,*,small_measured_parts=False):
    if type(pair_budget)!=int or not 0<=pair_budget<=2400:raise ValueError('invalid compact pair budget')
    if not pair_budget:return []
    captures={}; by_source=defaultdict(list); existing=defaultdict(list);seen=set(occupied)
    for k,e in sorted(entities.items()):
        if e['local_id'].startswith('floor:'):continue
        owner=(e['robot_id'],e['session_id'])
        if k in seen:
            if len(e['points']):existing[owner].append((e['points'].min(0),e['points'].max(0),e['points']))
            continue
        out=[]
        for fid in e['frames'][:5]:
            f=backend.keyframes[fid];sub=backend.submaps[f['submap_id']]
            if not sub['aligned'] or backend.robots.get(f['robot_id'])!=f['source_id']:continue
            ps=[s for s in f['surfaces'] if s['entity_id']==e['local_id'] and s['quality']>=.3]
            # Research ablation: a repeated, explicitly owned measured compact
            # patch may be smaller than the general entity extent minimum.
            lower=.045 if small_measured_parts and e['local_id'].startswith('mask:part:') else .075
            o=_observation(f,k,ps,sub['T_world_submap']@f['T_submap_camera'],min_extent=lower)
            if o is not None and o['extent']<=.70:
                o['tone']=np.median(o['cols'],axis=0);out.append(o)
        if len(out)<2:continue
        centers=np.stack([o['center'] for o in out]);size=np.median([o['extent'] for o in out])
        if np.ptp(centers,axis=0).max()>.11+.4*size:continue
        captures[k]=out;by_source[owner,e['feature_space_id']].append(k)
    # Recognized geometry, including an *alternative* local UID, occupies the
    # same physical patch. Veto if a majority of this patch falls on it.
    def covered(k):
        owner=(entities[k]['robot_id'],entities[k]['session_id'])
        for o in captures[k]:
            for lo,hi,p in existing[owner]:
                if np.linalg.norm(np.maximum(0,np.maximum(lo,o['min'])-np.minimum(hi,o['max'])))>.04:continue
                ds=cv2.batchDistance(o['pts'],np.ascontiguousarray(p,np.float32),cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
                if np.mean(ds<.04**2)>=.47:return True
        return False
    blocked={k for k in captures if covered(k)}
    profiles=[]
    for (owner,space),keys in sorted(by_source.items()):
        rows=[o for k in keys if k not in blocked for o in captures[k]]
        if rows:profiles.append((owner,space,rows,np.asarray([o['center'] for o in rows])))
    # Count the whole competing component before evaluating any of it. An
    # over-budget component abstains; no truncated/censored apparent winner.
    pairs=defaultdict(list);cost=defaultdict(int);parent={};stored=0
    def root(k):
        parent.setdefault(k,k)
        while parent[k]!=k:
            parent[k]=parent[parent[k]];k=parent[k]
        return k
    for i,(robot,space,left,_) in enumerate(profiles):
        for other,s,right,centers in profiles[:i]:
            if robot[0]==other[0] or s!=space:continue
            for l in left:
                delta=centers-l['center']
                for j in np.flatnonzero(np.einsum('ij,ij->i',delta,delta)<.175**2):
                    r=right[j];u,v=l['uid'],r['uid']
                    if not any(entities[k]['local_id'].startswith('mask:') for k in (u,v)):continue
                    if not _candidate(l,r):continue
                    a,b=(l,r) if u<v else (r,l);k=a['uid'],b['uid'];cost[k]+=1
                    if stored<6000:pairs[k].append((a,b));stored+=1
                    ra,rb=root(u),root(v)
                    if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
    components=defaultdict(list)
    for k in cost:components[root(k[0])].append(k)
    result=[];ev=defaultdict(list)
    for n,ks in sorted((sum(cost[k] for k in ks),sorted(ks)) for ks in components.values()):
        if n>pair_budget:break
        if any(len(pairs[k])!=cost[k] for k in ks):continue
        pair_budget-=n
        for k in ks:
            for a,b in pairs[k]:
                w=_match(a,b)
                if w:ev[k].append(w)
    rivals=defaultdict(list);witness={}
    for k,ws in ev.items():
        ws.sort(key=lambda w:(-w['score'],w['frames']))
        independent=_independent_witness(ws,backend)
        if independent:witness[k]=independent
        for uid in k:rivals[uid].append((ws[0]['score'],k))
    winner={}
    for k,rs in rivals.items():
        rs.sort(key=lambda r:(-r[0],r[1]))
        if len(rs)==1 or rs[0][0]-rs[1][0]>=.055:winner[k]=rs[0][1]
    for k,(x,y) in sorted(witness.items(),key=lambda row:(-min(w['score'] for w in row[1]),row[0])):
        if not all(winner.get(u)==k for u in k) or any(covered(u) for u in k):continue
        for u in k:
            v=entities[u];p=v['points'];existing[v['robot_id'],v['session_id']].append((p.min(0),p.max(0),p))
        pair=[x,y];best=x
        result.append(dict(members=list(k),dino=best['dino'],clip=None,overlap=best['overlap'],
            confidence=min(w['score'] for w in pair),witnesses=sorted({fid for w in pair for fid in w['frames']}),
            capture_examples=[dict(frames=w['frames'],fine_overlap=w['overlap'],dino=w['dino']) for w in pair],
            witness_surfaces={u:{w['frames'][i]:w['surface_ids'][i] for w in pair} for i,u in enumerate(k)},
            independently_corroborated=True,capture_pairs=len(ev[k]),best_capture_overlap=max(w['overlap'] for w in ev[k])))
    return result

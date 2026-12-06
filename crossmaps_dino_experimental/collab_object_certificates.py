"""Bounded, bidirectional RGB-D checks for direct source-local object labels.

No simulator inputs, inferred label, synthetic source ID, or change of pose. A
positive certificate requires depth AND colour support on *both* cameras, near
measured points assigned to the other local ID, from distinct capture pairs.
It supplements, rather than overrides, current registration and identity vetoes.
"""
from collections import defaultdict

import numpy as np
import cv2


def _sim(a,b):
    if a is None or b is None or a.shape!=b.shape:return -1.
    return float(np.dot(a,b))


def _mean(values):
    values=[v for v in values if v is not None]
    if not values or any(v.shape!=values[0].shape for v in values):return None
    a=np.mean(values,axis=0); n=np.linalg.norm(a)
    return a/n if n>1.e-6 else None


def _project(p,k):
    return p[:,:2]*[k[0,0],k[1,1]]/np.maximum(p[:,2:],.01)+[k[0,2],k[1,2]]


def _pixels(world,pose,k,depth,rgb,*,tolerance):
    view=(world-pose[:3,3])@pose[:3,:3]
    uv=np.rint(_project(view,k)).astype(np.int32)
    h,w=depth.shape
    ok=(view[:,2]>.1)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    pix=uv.clip((0,0),(w-1,h-1))
    zz=depth[pix[:,1],pix[:,0]]
    ok&=np.isfinite(zz)&(np.abs(zz-view[:,2])<=tolerance)
    return ok,rgb[pix[:,1],pix[:,0]].astype(np.float32)


def _observation(f,uid,surfaces,pose,*,min_extent=.075):
    if not surfaces:return
    pts=np.vstack([s['points_camera'] for s in surfaces])
    if len(pts)<8:return
    if len(pts)>96:pts=pts[np.linspace(0,len(pts)-1,96,dtype=int)]
    world=(pts@pose[:3,:3].T+pose[:3,3]).astype(np.float32)
    valid,colors=_pixels(world,pose,f['K'],f['depth'],f['rgb'],tolerance=.035)
    world,colors=world[valid],colors[valid]
    if len(world)<8:return
    minimum,maximum=np.quantile(world,[.05,.95],axis=0)
    extent=np.linalg.norm(maximum-minimum)
    if not min_extent<=extent<=1.85:return
    return dict(fid=f['id'],uid=uid,frame=f,pose=pose,pts=world,cols=colors,min=minimum,max=maximum,
                center=np.median(world,axis=0),extent=extent,segments=[str(s['local_id']) for s in surfaces],
                dino=_mean([s.get('capture_dino') for s in surfaces]),mem=_mean([s['dino'] for s in surfaces]),
                clip=_mean([s['clip'] for s in surfaces]))


def _photo_distance(left,right):
    # Combine brightness- and chroma-errors. No image-wide histogram, no
    # brightness normalization across an object and a neighboring surface.
    diff=left-right; lum=diff.mean(axis=1)
    return np.sqrt(np.mean((diff-lum[:,None])**2,axis=1)+.4*lum**2)


def _pair_inputs(a,b):
    """Cheap necessary conditions for a witness; one definition for scheduling and matching."""
    if np.linalg.norm(a['center']-b['center'])>.60:return
    gap=np.maximum(0,np.maximum(a['min'],b['min'])-np.minimum(a['max'],b['max']))
    if np.linalg.norm(gap)>.10:return
    sem=_sim(a['clip'],b['clip']); cap=_sim(a['dino'],b['dino'])
    # The segment prototype pools past views, sometimes even earlier bad
    # ownership. Prefer the descriptor on the measured pixels in THIS pair.
    app=cap if cap!=-1. else _sim(a['mem'],b['mem'])
    if app<.74 or (sem!=-1. and sem<.50):return
    return app,sem


def _matches(a,b):
    eligibility=_pair_inputs(a,b)
    if eligibility is None:return
    app,sem=eligibility
    pa,pb=a['pts'],b['pts']
    delta=pa[:,None]-pb[None,:]; d2=np.einsum('ijk,ijk->ij',delta,delta)
    support=[]
    for l,r,sq in ((a,b,d2),(b,a,d2.T)):
        nearest=sq.argmin(1)
        radius=.10
        near=sq[np.arange(len(nearest)),nearest]<radius**2
        f=r['frame']; ok,photo=_pixels(l['pts'],r['pose'],f['K'],f['depth'],f['rgb'],tolerance=.075)
        ok &= near
        ok &= (_photo_distance(l['cols'],photo)<24)&(_photo_distance(r['cols'][nearest],photo)<28)
        pts=l['pts'][ok]
        if len(pts)<6:return
        # Reject incidental edge contact; the actual matched points must
        # span an interior patch in two dimensions, not just a box side.
        axes=np.linalg.svd(pts-pts.mean(0),compute_uv=False)/np.sqrt(len(pts))
        if axes[1]<.018:return
        support.append((ok.mean(),len(pts),float(np.median(np.sqrt(sq[np.arange(len(nearest)),nearest][ok])))))
    rate=[r[0] for r in support]
    if min(rate)<.27 or max(rate)<.48:return
    direction=a['center']-b['center']; length=np.linalg.norm(direction)
    if length>.08:
        direction=direction/length
        p0,p1=np.quantile(pa@direction,[.08,.92]); q0,q1=np.quantile(pb@direction,[.08,.92])
        width=min(p1-p0,q1-q0)
        if width>.035 and min(p1,q1)-max(p0,q0)<.1*width:return
    score=.5*min(rate)+.22*max(rate)+.16*app+.12*(1-max(r[2] for r in support)/.10)
    return dict(frames=[a['fid'],b['fid']],surface_ids=[a['segments'],b['segments']],
                overlap=min(rate),coverages=rate,dino=app,clip=sem if sem>=0 else None,
                score=score,hits=[r[1] for r in support])


def _budgeted_pairs(captures,entities,budget):
    """Yield complete disjoint rival components, cheapest first.

    First count broad capture pairs/union their source-local owners, without
    retaining a candidate-pair list. One source track can span several rooms:
    never split its competition at a spatial bin or frame boundary. Re-enumerate
    only chosen components. At most `budget` pairs enter the narrow matcher.
    """
    uids=sorted(k for k,v in captures.items() if v)
    parent=list(range(len(uids)))
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        a,b=root(i),root(j)
        if a!=b:parent[max(a,b)]=min(a,b)
    def broad(owners):
        profiles=defaultdict(list)
        for i in owners:
            e=entities[uids[i]]
            profiles[e['robot_id'],e['feature_space_id']].append(i)
        # Only per-source arrays; no all-pairs matrix or crowded edge buffer.
        packed={}
        for profile in sorted(profiles):
            rows=[(i,o) for i in profiles[profile] for o in captures[uids[i]]]
            packed[profile]=(np.array([o['center'] for _,o in rows]),
                             np.array([i for i,_ in rows],dtype=np.intp),[o for _,o in rows])
        for source,(r,space) in enumerate(packed):
            for peer in list(packed)[:source]:
                if peer[0]==r or peer[1]!=space:continue
                xyz,who,obs=packed[peer]
                for i in profiles[r,space]:
                    for o in captures[uids[i]]:
                        delta=xyz-o['center']
                        near=np.flatnonzero(np.einsum('ij,ij->i',delta,delta)<=.60**2)
                        # Cheap necessary gates are not expensive projection
                        # attempts, and must not connect rooms through rivals
                        # the narrow matcher can prove impossible up front.
                        if len(near):
                            near=np.asarray([j for j in near if _pair_inputs(o,obs[j]) is not None],dtype=np.intp)
                            if len(near):yield i,o,who,obs,near

    counts=[0]*len(uids)
    for i,_,who,_,idx in broad(range(len(uids))):
        counts[i]+=len(idx)
        for j in np.unique(who[idx]):union(i,int(j))
    components=defaultdict(list)
    for i in range(len(uids)):components[root(i)].append(i)
    costs=sorted((sum(counts[i] for i in members),members) for members in components.values())
    remaining=budget
    for cost,members in costs:
        if cost==0:continue
        if cost>remaining:break  # remaining components cost at least this much
        # A disconnected component with fewer than two repeatable tracks
        # cannot confirm anything; don't charge it to the narrow budget.
        repeatable={entities[uids[i]]['robot_id'] for i in members
                    if len({o['frame']['stamp_ns'] for o in captures[uids[i]]})>=2}
        if len(repeatable)<2:continue
        remaining-=cost
        for _,l,_,obs,idx in broad(members):
            for j in idx:
                r=obs[j]
                yield (l,r) if l['uid']<r['uid'] else (r,l)


def _independent_witness(ws,backend):
    # A partial contact may veto a rival, but cannot confirm either parent.
    strong=[w for w in ws if w['overlap']>=.50 and max(w['coverages'])>=.60]
    for i,w in enumerate(strong):
        for prev in strong[:i]:
            fs=list(zip(prev['frames'],w['frames']))
            if (all(a!=b and backend.keyframes[a]['stamp_ns']!=backend.keyframes[b]['stamp_ns'] for a,b in fs)
                    and any(backend._distinct_views(backend.keyframes[a],backend.keyframes[b]) for a,b in fs)):
                return [prev,w]


def _duplicate_patch(native,mask):
    """Same SOURCE, SAME capture ownership certificate; never merges the IDs.

    Both sides must physically sample the same patch, with matching colour,
    across repeated original depth images. A merely nearby or nested part,
    mixed parent, or similar semantic appearance is not an alias.
    """
    by_frame={o['fid']:o for o in mask}
    strong=set();repeat_clean=set();clean=False
    for a in native:
        b=by_frame.get(a['fid'])
        if b is None:continue
        app=_sim(a['dino'],b['dino'])
        if app==-1.:app=_sim(a['mem'],b['mem'])
        if app<.80:return False
        delta=a['pts'][:,None]-b['pts'][None,:]
        sq=np.einsum('ijk,ijk->ij',delta,delta)
        rates=[]
        for l,r,rows in ((a,b,sq),(b,a,sq.T)):
            nearest=rows.argmin(1)
            near=rows[np.arange(len(rows)),nearest]<.04**2
            near&=_photo_distance(l['cols'],r['cols'][nearest])<24
            pts=l['pts'][near]
            if len(pts)<8:return False
            axes=np.linalg.svd(pts-pts.mean(0),compute_uv=False)/np.sqrt(len(pts))
            if axes[1]<.018:return False
            rates.append(near.mean())
        # A contrary co-observation vetoes even two excellent earlier views.
        if min(rates)<.60 or max(rates)<.80:return False
        if min(rates)>=.75 and max(rates)>=.88:
            stamp=a['frame']['stamp_ns']
            strong.add(stamp)
            clean|=min(rates)>=.86
            # One source is voxel-sampled, the other mask-sampled. Their
            # support densities differ even on an identical surface. Two
            # high-purity capture descriptors with almost complete support in
            # one direction and broad support in the other also establish
            # coincidence, without increasing the 4 cm neighborhood.
            cap=_sim(a['dino'],b['dino'])
            if min(rates)>=.80 and max(rates)>=.92 and cap>=.90:repeat_clean.add(stamp)
    return len(strong)>=2 and (clean or len(repeat_clean)>=2)


def separated_witnesses(examples):
    """Contrary evidence for this *whole-owner* pair, not for its parts.

    Both directions in BOTH selected independent views must disagree. Missing
    or one-sided evidence is not a contradiction. Never free the runner-up
    from competition just because the winning candidate failed this check.
    """
    if len(examples)!=2:return False
    for row in examples:
        distances=row.get('median_residual_m',())
        if len(distances)!=2 or not all(isinstance(d,(int,float)) and np.isfinite(d) and d>.04 for d in distances):
            return False
    return True


def _visible_in_peer(source,peer):
    """Fraction inside the other measured footprint with agreeing original depth.

    A convex image footprint is deliberately generous: it can spare a match
    from a veto, never establish an identity. No display masks or GT labels.
    """
    transform=lambda pts:(pts-peer['pose'][:3,3])@peer['pose'][:3,:3]
    xyz=transform(peer['pts'])
    uv=_project(xyz,peer['frame']['K']).astype(np.float32)
    if len(uv)<8 or not np.isfinite(uv).all() or np.min(xyz[:,2])<=.1:return None
    hull=cv2.convexHull(uv)
    if cv2.contourArea(hull)<9:return None
    xyz=transform(source['pts'])
    uv=_project(xyz,peer['frame']['K'])
    valid,_=_pixels(source['pts'],peer['pose'],peer['frame']['K'],peer['frame']['depth'],peer['frame']['rgb'],tolerance=.04)
    inside=sum(cv2.pointPolygonTest(hull,tuple(map(float,p)),True)>=-2. for p in uv[valid])
    return inside/len(xyz)


def _peer_disagrees(rates):
    return len(rates)==4 and all(x is not None and np.isfinite(x) and x < 1/3 for x in rates)


def object_certificates(backend, entities, *, pair_budget=1200, audit=None, native_claims=()):
    """Return positive, mutually exclusive object-link certificates only.

    Deterministic budget bounds the number of capture-pair comparisons. Only
    direct current robot/session labels and confirmed submap poses are used.
    Return nothing if an ambiguous competitor prevents unique confirmation.
    """
    if not isinstance(pair_budget,int) or not 0<=pair_budget<=5000:
        raise ValueError('invalid object certificate budget')
    if pair_budget==0:return []
    captures=defaultdict(list); poses={}
    for uid,e in entities.items():
        src=backend.robots.get(e['robot_id'])
        if src is None or backend.sessions[src]['session_id']!=e['session_id']:continue
        for fid in e['frames'][:5]:
            f=backend.keyframes[fid]; sm=backend.submaps[f['submap_id']]
            if not sm['aligned']:continue
            p=poses.get(fid)
            if p is None:
                p=sm['T_world_submap']@f['T_submap_camera']; poses[fid]=p
            surfaces=[s for s in f['surfaces'] if s.get('entity_id')==e['local_id'] and s.get('quality',0)>=.3]
            obs=_observation(f,uid,surfaces,p)
            if obs is not None:captures[uid].append(obs)
    competitors=defaultdict(list); evidence=defaultdict(list)
    # Only track alternatives that currently claim a native endpoint. Lack of
    # budget, missing capture data, or one incidental contact is not proof
    # that another already accepted owner should get out of the way.
    tested={}
    for l,r in _budgeted_pairs(captures,entities,pair_budget):
        key=(l['uid'],r['uid'])
        if key in native_claims:
            stamps=tested.setdefault(key,(set(),set()))
            for side,obs in zip(stamps,(l,r)):side.add(obs['frame']['stamp_ns'])
        w=_matches(l,r)
        if w is not None:evidence[key].append(w)
    for key,ws in evidence.items():
        ws.sort(key=lambda w:(-w['score'],w['frames']))
        for x in key:competitors[x].append((ws[0]['score'],key))
    corroborated={}
    def witness(key):
        if key not in corroborated:corroborated[key]=_independent_witness(evidence[key],backend)
        return corroborated[key]
    clear={};aliases={};shadowed=defaultdict(set)
    for uid,rows in competitors.items():
        rows.sort(key=lambda t:(-t[0],t[1]))
        def peer(key):return key[1] if key[0]==uid else key[0]
        # Consider a native endpoint only if its cross-rover evidence would
        # independently qualify on its own. Never rescue it from another E
        # rival, different robot/session, or a genuinely different mask.
        native=next(((s,k) for s,k in rows if not entities[peer(k)]['local_id'].startswith('mask:')),None)
        if native is not None and any(entities[peer(k)]['local_id'].startswith('mask:') for _,k in rows) and witness(native[1]):
            native_score,native_key=native;nu=peer(native_key);ne=entities[nu]
            rivals=[]
            for score,key in rows:
                mu=peer(key);me=entities[mu]
                if (not me['local_id'].startswith('mask:') or score<native_score-.075
                        or (ne['robot_id'],ne['session_id'])!=(me['robot_id'],me['session_id'])):
                    rivals.append((score,key));continue
                pair=(nu,mu)
                if pair not in aliases and len(aliases)<max(1,pair_budget//12):
                    aliases[pair]=_duplicate_patch(captures[nu],captures[mu])
                if aliases.get(pair):shadowed[native_key].add(mu)
                else:rivals.append((score,key))
            rows=rivals
        if len(rows)==1 or rows[0][0]-rows[1][0]>=.075:clear[uid]=rows[0][1]
    winners={key for key in evidence if all(clear.get(x)==key for x in key) and witness(key)}
    # Do not emit another cross-rover ID for a mask whose native representative
    # just won. No permanent alias, no membership or label transfer on output.
    covered={u for key in winners for u in shadowed[key]}
    results=[]
    for members,ws in sorted(evidence.items()):
        if members not in winners or covered.intersection(members):continue
        pair=corroborated[members]
        by_member={u:{w['frames'][i]:w['surface_ids'][i] for w in pair} for i,u in enumerate(members)}
        best=pair[0]
        # Diagnostics for the two selected capture pairs only. Use *all* valid
        # measured object points, not the subset that passed a photometric
        # check. Keep the shadow and gated arms on exactly the same witnesses.
        examples=[]; selected=[]
        for w in pair:
            samples=tuple(next(o for o in captures[u] if o['fid']==fid) for u,fid in zip(members,w['frames']))
            selected.append(samples)
            left,right=(obs['pts'] for obs in samples)
            dist=np.linalg.norm(left[:,None]-right[None,:],axis=2)
            examples.append(dict(frames=w['frames'],fine_overlap=w['overlap'],dino=w['dino'],
                                 median_residual_m=[float(np.median(dist.min(axis=i))) for i in (1,0)]))
        separated=separated_witnesses(examples)
        enabled=getattr(backend,'config',{}).get('object_residual_guard',False)
        if separated and (enabled or audit is not None):
            rates=[_visible_in_peer(x,y) for a,b in selected for x,y in ((a,b),(b,a))]
            if audit is not None:audit[members]=rates
            if enabled and _peer_disagrees(rates):continue
        row=dict(members=list(members),dino=best['dino'],clip=best['clip'],overlap=best['overlap'],
            confidence=min(w['score'] for w in pair),witnesses=sorted({fid for w in pair for fid in w['frames']}),
            capture_examples=examples,
            witness_surfaces=by_member,independently_corroborated=True,
            capture_pairs=len(ws),best_capture_overlap=max(w['overlap'] for w in ws))
        # Compare actual alternatives using the SAME original-pixel test.
        # Even the weaker winning witness must beat the rival's best. Never
        # override an unmeasured, one-capture or independently supported rival.
        compared={}
        for other,stamps in tested.items():
            if other==members or not set(members).intersection(other) or min(map(len,stamps))<2:continue
            ws_other=evidence.get(other,())
            score=ws_other[0]['score'] if ws_other else None
            if score is not None and (row['confidence']-score<.075 or witness(other)):continue
            compared[other]=dict(members=list(other),best_score=score,
                                 tested_stamps=[len(x) for x in stamps])
        if compared:row['weaker_native_claims']=[compared[k] for k in sorted(compared)]
        results.append(row)
    return results

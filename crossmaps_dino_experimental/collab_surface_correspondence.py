"""Reversible *parts of surfaces*, not a shared segmentation or entity union.

Predictions consume only measured raw source segments, calibrated RGB-D and
confirmed estimated camera poses. Support indices index the immutable
camera-coordinate point array of the raw segment at that exact capture.
"""
from collections import defaultdict
from itertools import combinations
import numpy as np

from collab_backend import identifier

MAX_FRAME_PAIRS = 96
MAX_SURFACES = 48
MAX_POINTS = 144
MAX_RELATIONS = 192
MAX_FOLLOW_FRAMES = 24
MAX_FOLLOW_OUTPUT = 8


def _mapped(T, xyz):
    return xyz @ T[:3,:3].T + T[:3,3]


def _pixels(f,p):
    d,k,rgb=f['depth'],f['K'],f['rgb']
    h,w=d.shape
    uv=np.rint(p[:,:2]/np.maximum(.05,p[:,2:])*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]).astype(int)
    u,v=uv.T
    uv=uv.clip([0,0],[w-1,h-1]); x,y=uv.T
    z=d[y,x]
    vis=(p[:,2]>.18)&(u>=0)&(v>=0)&(u<w)&(v<h)&np.isfinite(z)&(np.abs(z-p[:,2])<.04)
    return vis,rgb[y,x].astype(np.float32)


def _camera_agrees(f,g,T):
    """Fixed image-wide test independent of queried parts, in both directions."""
    for a,b,m in ((f,g,T),(g,f,np.linalg.inv(T))):
        h,w=a['depth'].shape
        y,x=np.meshgrid(np.linspace(2,h-3,18,dtype=int),np.linspace(2,w-3,26,dtype=int),indexing='ij')
        x,y=x.ravel(),y.ravel();z=a['depth'][y,x];k=a['K']
        ok=np.isfinite(z)&(z>.2)&(z<7)
        x,y,z=x[ok],y[ok],z[ok]
        p=np.column_stack(((x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z))
        vis,color=_pixels(b,_mapped(m,p))
        agrees=vis&(np.abs(color-a['rgb'][y,x]).mean(axis=1)<22)
        cells=3*y//h*4+4*x//w
        if agrees.sum()<75 or (np.bincount(cells[agrees],minlength=12)>=5).sum()<6:return False
    return True


def _observations(f):
    out=[]
    # Exclude derived mask/wall/floor hypotheses which may duplicate raw
    # segments in the SAME capture. A parent entity is *not* required.
    raw=[s for s in f['surfaces'] if str(s['local_id']).isdigit() and s.get('quality',0.)>=.3]
    raw.sort(key=lambda s:(-min(len(s['points_camera']),MAX_POINTS),str(s['local_id'])))
    for s in raw[:MAX_SURFACES]:
        v=s.get('capture_dino')
        if v is None: v=s.get('dino')
        if v is None:continue
        v=np.asarray(v,dtype=np.float32);norm=np.linalg.norm(v)
        if v.ndim!=1 or not np.isfinite(norm) or norm<1e-6:continue
        p=np.asarray(s['points_camera'],dtype=np.float32)
        ix=np.flatnonzero(np.isfinite(p).all(axis=1)&(p[:,2]>.18)&(p[:,2]<7))
        if len(ix)>MAX_POINTS:ix=ix[np.linspace(0,len(ix)-1,MAX_POINTS,dtype=int)]
        ok,col=_pixels(f,p[ix]);ix=ix[ok]
        if len(ix)<7:continue
        out.append(dict(sid=str(s['local_id']),parent=s.get('entity_id'),p=p[ix],ix=ix,c=col[ok],v=v/norm))
    return out


def _contacts(f,g,T,bank):
    left,right=bank[f['id']],bank[g['id']]
    if not left or not right:return []
    rev=np.linalg.inv(T)
    def side(rows,peer,m):
        res=[]
        for o in rows:
            p=_mapped(m,o['p']);vis,col=_pixels(peer,p)
            ok=vis&(np.abs(col-o['c']).mean(1)<20)
            res.append((p,ok,o['p'].min(0),o['p'].max(0)))
        return res
    A,B=side(left,g,T),side(right,f,rev)
    hits=[]
    for a,(p,va,_,_) in zip(left,A):
        if va.sum()<7:continue
        lo,hi=p.min(0),p.max(0)
        for b,(_,vb,blo,bhi) in zip(right,B):
            if vb.sum()<7 or np.any(lo>bhi+.032) or np.any(blo>hi+.032):continue
            if a['v'].shape!=b['v'].shape or (sim:=float(a['v']@b['v']))<.78:continue
            # One vote per actual measured point on EITHER surface: duplicates
            # or a few samples near a long shared edge can't manufacture overlap.
            q=b['p']; delta=p[:,None]-q[None,:]; d2=np.einsum('ijk,ijk->ij',delta,delta)
            near=d2.argmin(1);i=np.flatnonzero((d2.argmin(0)[near]==np.arange(len(p))) & va & vb[near] &
                (d2[np.arange(len(p)),near]<.032**2) & (np.abs(a['c']-b['c'][near]).mean(1)<20))
            if len(i)<7:continue
            j=near[i]; frac=min(len(i)/len(p),len(i)/len(q))
            if frac<.10 or max(len(i)/len(p),len(i)/len(q))<.23:continue
            xyz=(p[i]+q[j])*.5; spread=np.linalg.svd(xyz-xyz.mean(0),compute_uv=False)/np.sqrt(len(i))
            if spread[1]<.016:continue
            resid=float(np.sqrt(np.median(d2[i,j])))
            if resid>.024:continue
            hits.append(dict(parts=(a['sid'],b['sid']),parents=(a['parent'],b['parent']),indices=(a['ix'][i],b['ix'][j]),
                        coords=(a['p'][i],q[j]),residual=resid,dino=sim))
    # If two hypotheses claim the same point on either end, that region
    # is ambiguous. A part may still have disjoint counterparts.
    owners=defaultdict(set);ambiguous=set()
    for n,h in enumerate(hits):
        for side_ix,ixs in enumerate(h['indices']):
            for ix in ixs:owners[side_ix,h['parts'][side_ix],int(ix)].add(n)
    for n,h in enumerate(hits):
        if any(sum(len(owners[s,h['parts'][s],int(i)])>1 for i in ix)>len(ix)*.15 for s,ix in enumerate(h['indices'])):
            ambiguous.add(n)
    return [h for n,h in enumerate(hits) if n not in ambiguous]


def _moved(a,b):
    X,Y=a['T_local_camera'],b['T_local_camera']
    return np.linalg.norm(X[:3,3]-Y[:3,3])>=.08 or (np.trace(X[:3,:3].T@Y[:3,:3])-1)/2<.995


def _same_patch(x,y):
    if np.linalg.norm(x.mean(0)-y.mean(0))>.22:return False
    delta=x[:,None]-y[None,:];d2=np.einsum('ijk,ijk->ij',delta,delta)
    return all(np.count_nonzero(d2.min(axis=i)<.045**2)>=max(4,.26*n) for i,n in ((1,len(x)),(0,len(y))))


def _pixel_claims(frames,bank,fid,sid,indices):
    o=next(o for o in bank[fid] if o['sid']==sid)
    p=o['p'][np.searchsorted(o['ix'],indices)]
    k=frames[fid]['K']
    pix=np.rint(p[:,:2]/p[:,2:] * [k[0,0],k[1,1]] + [k[0,2],k[1,2]]).astype(int)
    return [(fid,int(x),int(y)) for x,y in pix]


def _seed_claims(frames,rows,bank):
    claims=defaultdict(set);used=defaultdict(set)
    for row in rows:
        for w in row['witnesses']:
            for i,e in enumerate(row['endpoints']):
                keys=_pixel_claims(frames,bank,w['frames'][i],e['segment_id'],w['support_indices'][i])
                for k in keys:claims[k].add(row['id'])
                used[row['id']].update(keys)
    # Distinct raw segments can include identical source pixels. Do not create
    # two IDs for the same region just because its local segment handles differ.
    return [r for r in rows if all(len(claims[k])==1 for k in used[r['id']])],claims


def _follow(frames, rows, bank,ownership,excluded):
    """Reobserve the same *points*, not the full parent. No chaining from a follow-up.

    Both original witnesses from this source must independently reproject into
    the same measured points today. Never copy its old boundaries forward.
    """
    by_source=defaultdict(list)
    for f in frames.values():by_source[f['robot_id'],f['session_id']].append(f)
    proposals=defaultdict(list)
    for row in rows:
        for s,end in enumerate(row['endpoints']):
            ref=[]
            for w in row['witnesses']:
                f=frames[w['frames'][s]];ix=np.asarray(w['support_indices'][s])
                o=next(o for o in bank[f['id']] if o['sid']==end['segment_id'])
                idx=np.searchsorted(o['ix'],ix)
                ref.append((f,o['v'],_mapped(f['T_local_camera'],o['p'][idx]),o['c'][idx]))
            # Do not use inter-robot clocks as a proxy for causality. Each
            # follow-up is later than both of *its source's* reference frames;
            # this remains a revision snapshot, not an online decision log.
            stamp=max(f['stamp_ns'] for f,*_ in ref)
            candidates=[]
            for f in by_source[end['robot_id'],end['session_id']]:
                if f['stamp_ns']<=stamp or f['feature_space_id']!=ref[0][0]['feature_space_id']:continue
                inv=np.linalg.inv(f['T_local_camera'])
                local=[_mapped(inv,w) for _,_,w,_ in ref]
                if not all((_pixels(f,p)[0]).sum()>=5 for p in local):continue
                candidates.append((f,local))
            candidates.sort(key=lambda x:(x[0]['stamp_ns'],x[0]['id']))
            if len(candidates)>MAX_FOLLOW_FRAMES:
                candidates=[candidates[k] for k in np.linspace(0,len(candidates)-1,MAX_FOLLOW_FRAMES,dtype=int)]
            for f,local in candidates:
                fid=f['id']
                if fid not in bank:bank[fid]=_observations(f)
                hits=[]
                for o in bank[fid]:
                    if any(v.shape!=o['v'].shape or v@o['v']<.78 for _,v,*_ in ref):continue
                    p=o['p'];lo,hi=p.min(0),p.max(0)
                    if any(np.any(lo>q.max(0)+.035) or np.any(hi<q.min(0)-.035) for q in local):continue
                    valid=np.ones(len(p),bool)
                    for (a,_,_,col),q in zip(ref,local):
                        diff=p[:,None]-q[None,:];ds=np.einsum('ijk,ijk->ij',diff,diff)
                        target=ds.argmin(1);ask=np.arange(len(p))
                        seen,projected=_pixels(a,_mapped(np.linalg.inv(a['T_local_camera'])@f['T_local_camera'],p))
                        now,back=_pixels(f,q)
                        valid&=(ds.argmin(0)[target]==ask)&(ds[ask,target]<.035**2)&seen&now[target]
                        valid&=(np.abs(o['c']-col[target]).mean(1)<19)&(np.abs(o['c']-projected).mean(1)<19)&(np.abs(back[target]-col[target]).mean(1)<19)
                    points=p[valid];n=len(points)
                    if n<max(5,.19*min(len(q) for q in local)):continue
                    if (np.linalg.svd(points-points.mean(0),compute_uv=False)/np.sqrt(n))[1]<.015:continue
                    hits.append((o,o['ix'][valid]))
                # Never choose between plausible local segment candidates. Two
                # plausible owners cannot be treated as independent support.
                if len(hits)!=1:continue
                o,ix=hits[0];r=dict(frame=fid,robot_id=f['robot_id'],session_id=f['session_id'],segment_id=o['sid'],
                                    parent_local_id=o['parent'],support_indices=ix.tolist())
                proposals[row['id'],s].append(r)
                for k in _pixel_claims(frames,bank,fid,o['sid'],ix):ownership[k].add(row['id'])
    for row in rows:
        row['reobservations']=[]
        for s in range(2):
            hits=[x for x in proposals[row['id'],s] if all(len(ownership[k])==1
                    for k in _pixel_claims(frames,bank,x['frame'],x['segment_id'],x['support_indices']))]
            for n in np.linspace(0,len(hits)-1,min(MAX_FOLLOW_OUTPUT,len(hits)),dtype=int):row['reobservations'].append(hits[n])
    if excluded:
        def forbidden(row):
            parts=[]
            for s,e in enumerate(row['endpoints']):
                ids={w['parent_local_ids'][s] for w in row['witnesses']}
                ids.update(o['parent_local_id'] for o in row['reobservations'] if o['robot_id']==e['robot_id'])
                parts.append({identifier('entity',e['robot_id'],e['session_id'],str(i)) for i in ids if i is not None})
            return any(identifier('entity_link',*sorted((a,b))) in excluded for a in parts[0] for b in parts[1])
        rows[:]=[r for r in rows if not forbidden(r)]


def _schedule(fs, poses, direct, veto):
    # Give every capture a chance before spending the budget on alternate
    # partners in one stationary hold. Order of arrival is not an input.
    def key(f):return (f['stamp_ns'],f['robot_id'],f['id'])
    groups=defaultdict(list)
    for f in sorted(fs,key=key):
        groups[f['robot_id']].append(f)
    for r,rows in groups.items():
        if len(rows)>96:groups[r]=[rows[k] for k in np.linspace(0,len(rows)-1,96,dtype=int)]
    ranks=defaultdict(list);pairs={}
    for a,b in combinations(sorted(groups),2):
        for f in groups[a]:
            for g in groups[b]:
                pair=(f['id'],g['id'])
                if frozenset(pair) in veto or f.get('feature_space_id')!=g.get('feature_space_id'):continue
                X,Y=poses[pair[0]],poses[pair[1]];d=np.linalg.norm(X[:3,3]-Y[:3,3]);ang=X[:3,2]@Y[:3,2]
                if d>2.1 or ang<.72:continue
                score=d*.55+2*(1-ang)-.25*(pair in direct)
                pairs[pair]=(f,g);ranks[f['id']].append((score,pair));ranks[g['id']].append((score,pair))
    for r in ranks.values():r.sort()
    ordered={}
    for i in range(3):
        wave=sorted({r[i][1] for r in ranks.values() if len(r)>i and r[i][1] not in ordered},
                    key=lambda p:(max(key(x) for x in pairs[p]),p))
        remain=MAX_FRAME_PAIRS-len(ordered)
        if len(wave)>remain:wave=[wave[k] for k in np.linspace(0,len(wave)-1,remain,dtype=int)]
        ordered.update(dict.fromkeys(wave))
        if len(ordered)>=MAX_FRAME_PAIRS:break
    return [pairs[p] for p in ordered]


def surface_correspondences(frames, poses, sessions, *, factors=(), excluded=(), enabled=True):
    """Pure query over one confirmed snapshot; does not write segments, owners or graph factors."""
    empty=dict(schema=1,relations=[],coverage=dict(scheduled_pairs=0,audited_pairs=0,uncorroborated_segment_pairs=0,omitted=0))
    if not enabled:return empty
    seen=set(); current={}
    for f in sorted(frames,key=lambda t:(t['stamp_ns'],t['id'])):
        stamp=(f['robot_id'],f['session_id'],f['stamp_ns'])
        if (f['id'] in poses and f['session_id']==sessions.get(f['robot_id']) and stamp not in seen and
                  all(f.get(k) is not None for k in ('rgb','depth','K','surfaces','T_local_camera','feature_space_id'))):
            seen.add(stamp);current[f['id']]=f
    frames=current
    direct={};veto=set()
    for e in factors:
        if e.get('kind')!='loop':continue
        pair=(e.get('source_frame'),e.get('target_frame'))
        if not all(fid in frames for fid in pair):continue
        if e.get('operator_decision') and not e.get('active'):veto.add(frozenset(pair));continue
        if e.get('state')!='accepted' or not e.get('active') or e.get('T_targetcamera_sourcecamera') is None:continue
        m=np.array(e['T_targetcamera_sourcecamera']);direct[pair]=m;direct[pair[::-1]]=np.linalg.inv(m)
    scheduled=_schedule(frames.values(),poses,direct,veto);bank={};pool=defaultdict(list);passed=0
    for f,g in scheduled:
        ids=(f['id'],g['id']);T=direct.get(ids)
        if T is None:T=np.linalg.inv(poses[g['id']])@poses[f['id']]
        if not _camera_agrees(f,g,T):continue
        passed+=1
        for t in (f,g):
            if t['id'] not in bank:bank[t['id']]=_observations(t)
        for h in _contacts(f,g,T,bank):
            if all(p is not None for p in h['parents']):
                parents=sorted(identifier('entity',t['robot_id'],t['session_id'],str(p)) for t,p in zip((f,g),h['parents']))
                if identifier('entity_link',*parents) in excluded:continue
            endpoints=tuple((t['robot_id'],t['session_id'],sid) for t,sid in zip((f,g),h['parts']))
            h['frames']=ids
            h['local']=[_mapped(t['T_local_camera'],q) for t,q in zip((f,g),h.pop('coords'))]
            h['pose_source']='accepted_rgbd' if ids in direct else 'confirmed_map'
            pool[endpoints].append(h)
    rows=[]
    for key,ws in pool.items():
        ws.sort(key=lambda h:(-len(h['indices'][0]),h['residual'],h['frames']))
        witness=next(((a,b) for a,b in combinations(ws,2) if all(frames[x]['stamp_ns']!=frames[y]['stamp_ns'] for x,y in zip(a['frames'],b['frames']))
            and any(_moved(frames[x],frames[y]) for x,y in zip(a['frames'],b['frames']))
            and all(_same_patch(x,y) for x,y in zip(a['local'],b['local']))),None)
        if not witness:continue
        rows.append(dict(id=identifier('patch_correspondence',*(v for k in key for v in k)),type='same_measured_patch',
            endpoints=[dict(robot_id=r,session_id=s,segment_id=i) for r,s,i in key],
            witnesses=[dict(frames=list(h['frames']),support_indices=[i.tolist() for i in h['indices']],
                parent_local_ids=list(h['parents']),pose_source=h['pose_source'],dino=h['dino'],median_residual_m=h['residual']) for h in witness]))
    rows.sort(key=lambda e:(-min(len(w['support_indices'][0]) for w in e['witnesses']),e['id']))
    qualified=len(rows)
    rows,claims=_seed_claims(frames,rows,bank)
    kept=rows[:MAX_RELATIONS]
    _follow(frames,kept,bank,claims,excluded)
    return dict(schema=1,relations=kept,coverage=dict(scheduled_pairs=len(scheduled),audited_pairs=passed,
        uncorroborated_segment_pairs=len(pool)-qualified,omitted=max(0,len(rows)-MAX_RELATIONS)))

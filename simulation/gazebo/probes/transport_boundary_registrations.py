"""Extend fixed direct camera registrations to nearby new synchronous captures.

Evaluation-only, no graph, physical motion or GT. A source must stay within a
tight supported odometry neighborhood; both directions must agree with broad,
nonplanar measured depth without refining the inherited pose. Direct matches
are terminal estimates: requiring earlier endpoint timestamps does NOT imply
their acceptance was already known online. Output contains no new constraints.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np

from preassign_shared import clip_order, _sensor_digest
from registered_object_support import digest, save


SPAN_NS=45_000_000_000
TRAVEL_M=.75
ANGLE_DEG=25.


def pose4(value):
    p=np.asarray(value,dtype=float)
    if (p.shape!=(4,4) or not np.isfinite(p).all() or not np.allclose(p[3],[0,0,0,1],atol=1e-5)
        or not np.allclose(p[:3,:3].T@p[:3,:3],np.eye(3),atol=2e-4)
        or abs(np.linalg.det(p[:3,:3])-1)>.0003):raise ValueError('Not a rigid camera transform')
    return p


def delta(a,b):
    t=np.linalg.inv(a)@b
    return float(np.linalg.norm(t[:3,3])),float(np.degrees(np.arccos(np.clip((np.trace(t[:3,:3])-1)/2,-1.,1.))))


def transport(a0,b0,seed,a1,b1):
    """Local source poses map camera to local; seed maps camera A0 to B0."""
    return np.linalg.inv(b1)@b0@seed@np.linalg.inv(a0)@a1


def progress(rows):
    """Accumulated *sampled* path, not only endpoint displacement. Reject gaps in continuity."""
    out={}
    chain=0;distance=turn=0.;last=None;token=None
    for r in sorted(rows,key=lambda x:x['ns']):
        ident=r['session'],r['calibration']
        if not r['allowed'] or last is None or token!=ident:
            chain+=1;distance=turn=0.
        else:
            dx,da=delta(last,r['pose']);distance+=dx;turn+=da
        out[r['ns']]=(chain,distance,turn)
        last=r['pose'] if r['allowed'] else None;token=ident
    return out


def within(hist,start,end):
    if not 0<end-start<=SPAN_NS:return None
    c0,d0,a0=hist[start];c1,d1,a1=hist[end]
    d,a=d1-d0,a1-a0
    return (d,a) if c0==c1 and 0<=d<=TRAVEL_M and 0<=a<=ANGLE_DEG else None


def cells(y,x,h,w):
    tile=6*np.minimum(3,4*y//h)+np.minimum(5,6*x//w)
    n=np.bincount(tile,minlength=24)
    return int(np.count_nonzero(n>=max(6,.12*h*w/24)))


def surface(z,K):
    """Strided optical samples and measured tangent normals; ignore depth discontinuities."""
    y,x=np.indices(z.shape); xyz=np.stack([(x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z],axis=-1)
    valid=np.isfinite(z)&(z>.18)&(z<7.)
    a=xyz[1:-1,2:]-xyz[1:-1,:-2];b=xyz[2:,1:-1]-xyz[:-2,1:-1]
    n=np.cross(a,b);norm=np.linalg.norm(n,axis=2)
    good=valid[1:-1,1:-1].copy()
    for g in (z[1:-1,2:],z[1:-1,:-2],z[2:,1:-1],z[:-2,1:-1]):
        good &= np.isfinite(g)&(np.abs(g-z[1:-1,1:-1])<.08+.02*z[1:-1,1:-1])
    good &= np.isfinite(norm)&(norm>1e-7)
    normals=np.zeros_like(xyz);normals[1:-1,1:-1][good]=n[good]/norm[good,None]
    return z,K,xyz,valid,normals


def support(a,b,T):
    z1,_,xyz,v1,normals=a;z,K,_,_,_=b
    y,x=np.where(v1);pts=xyz[y,x]@T[:3,:3].T+T[:3,3];d=pts[:,2]
    u=np.rint(pts[:,0]*K[0,0]/np.maximum(.001,d)+K[0,2]).astype(int)
    v=np.rint(pts[:,1]*K[1,1]/np.maximum(.001,d)+K[1,2]).astype(int)
    inside=(u>=0)&(u<z.shape[1])&(v>=0)&(v<z.shape[0])&(d>.18)&(d<7.)
    idx=np.flatnonzero(inside);td=z[v[idx],u[idx]];idx=idx[np.isfinite(td)&(td>.18)&(td<7.)]
    hit=idx[np.abs(z[v[idx],u[idx]]-d[idx])<=.035+.010*d[idx]]
    viewed=len(hit)/max(1,len(idx));whole=len(hit)/max(1,len(y))
    src=cells(y[hit],x[hit],*z1.shape);dst=cells(v[hit],u[hit],*z.shape)
    nn=normals[y[hit],x[hit]];nn=nn[np.einsum('ij,ij->i',nn,nn)>.9]
    second=float(np.linalg.eigvalsh(nn.T@nn/max(1,len(nn)))[1]) if len(nn) else 0.
    mid=float(np.percentile(d[hit],90)-np.percentile(d[hit],10)) if len(hit) else 0.
    return dict(ok=bool(len(hit)>=100 and whole>=.28 and viewed>=.65 and min(src,dst)>=8
                        and len(nn)>=80 and second>=.04 and mid>=.22),
        matched=len(hit),testable=len(idx),all_valid=len(y),agreement=viewed,source_support=whole,
        source_tiles=src,target_tiles=dst,second_normal_eigenvalue=second,depth_spread_m=mid)


def load_json(p):return json.loads(p.read_bytes())


def run(clip,packets,geometry,config,out):
    if out.exists() or '.runtime' in out.resolve().parts:raise ValueError('Choose a new scratch/receipt destination')
    m=load_json(clip/'manifest.json');direct=load_json(geometry)
    if (direct['manifest_sha256']!=digest(clip/'manifest.json') or direct['config_sha256']!=digest(config)
        or 'terminal_direct_pairs' not in direct or 'transported_pairs' in direct):raise ValueError('Wrong seed bank')
    cams={};bank=hashlib.sha256();sensors=hashlib.sha256()
    for ns,robot,path in clip_order(m):
        pp=packets/path;bank.update(bytes.fromhex(digest(pp)));sensors.update(bytes.fromhex(digest(clip/path)))
        with np.load(clip/path,allow_pickle=False) as s,np.load(pp,allow_pickle=False) as p:
            meta=json.loads(str(p['metadata']));po=pose4(s['T_local_camera']);cal=s['K']
            if (meta['stamp_ns']!=ns or meta['robot_id']!=robot or int(s['stamp_ns'])!=ns
                or not np.allclose(po,p['T_local_camera']) or not np.allclose(cal,p['K'])
                or meta['sensor_sha256']!=_sensor_digest(s['bgr'],s['depth'])):raise ValueError('Mismatched sensor packet')
            cams[path]=dict(ns=ns,robot=robot,pose=po,session=meta['session_id'],calibration=meta['calibration_id'],
                            allowed=bool(meta['integration_allowed']),optical=meta['sensor_sha256'])
    if bank.hexdigest()!=direct['native_packet_sha256']:raise ValueError('Different native inputs')
    history={r:progress([v for v in cams.values() if v['robot']==r]) for r in ('rover_a','rover_b')}
    seeds=[];endpoints=set();direct_images=set();direct_a=set();direct_b=set()
    for row in direct['terminal_direct_pairs']:
        a,b=row['source'],row['target'];T=pose4(row['T'])
        if cams[a]['robot']=='rover_b':a,b,T=b,a,np.linalg.inv(T)
        if cams[a]['robot']!='rover_a' or cams[b]['robot']!='rover_b':raise ValueError('Expected inter-rover loop')
        seeds.append((row['id'],cams[a],cams[b],T));endpoints.update([a,b])
        img_a,img_b=cams[a]['optical'],cams[b]['optical']
        direct_images.add((img_a,img_b));direct_a.add(img_a);direct_b.add(img_b)
    @lru_cache(maxsize=8)
    def frame(path):
        with np.load(clip/path,allow_pickle=False) as d:
            k=np.array(d['K'],float);step=max(1,d['depth'].shape[1]//120);k[:2]/=step
            return surface(d['depth'][::step,::step].astype(float),k)
    st=Counter();edges=[];repeated=set();chosen_seeds=Counter()
    at={r:{v['ns']:p for p,v in cams.items() if v['robot']==r} for r in history}
    for ns in sorted(set(at['rover_a']) & set(at['rover_b'])):
        pa,pb=at['rover_a'][ns],at['rover_b'][ns];a,b=cams[pa],cams[pb];st['synchronized_pairs']+=1
        if pa in endpoints or pb in endpoints:st['already_direct_endpoint']+=1;continue
        if not a['allowed'] or not b['allowed']:st['integration_disallowed']+=1;continue
        candidates=[]
        for sid,a0,b0,T in seeds:
            da=within(history['rover_a'],a0['ns'],ns);db=within(history['rover_b'],b0['ns'],ns)
            if da is None or db is None:continue
            mat=transport(a0['pose'],b0['pose'],T,a['pose'],b['pose'])
            candidates.append((max(ns-a0['ns'],ns-b0['ns']),da[0]+db[0],sid,da,db,mat))
        st['within_bound_seed_hypotheses']+=len(candidates)
        if not candidates:st['no_bounded_prior_seed']+=1;continue
        st['pairs_with_seed']+=1
        optical=(a['optical'],b['optical'])
        if optical in direct_images:st['repeated_direct_optical_pair']+=1;continue
        if optical in repeated:st['repeated_accepted_optical_pair']+=1;continue
        good=[]
        for age,travel,sid,da,db,mat in sorted(candidates,key=lambda x:x[:3]):
            f=support(frame(pa),frame(pb),mat);rev=support(frame(pb),frame(pa),np.linalg.inv(mat))
            st['depth_tested_seed_hypotheses']+=1
            if f['ok'] and rev['ok']:good.append((age,sid,da,db,mat,f,rev))
        st['passing_seed_hypotheses']+=len(good)
        if not good:st['no_bidirectional_depth']+=1;continue
        age,sid,da,db,mat,f,rev=good[0]
        if any((lambda e:e[0]>.08 or e[1]>5)(delta(mat,h[4])) for h in good[1:]):
            st['conflicting_sensors_supported_seeds']+=1;continue
        repeated.add(optical);chosen_seeds[sid]+=1
        edges.append(dict(id=f'transported:{ns}',seed_id=sid,source=pa,target=pb,T=mat.tolist(),
            seed_max_age_s=age/1e9,source_travel_m_deg=da,target_travel_m_deg=db,
            source_new_rgbd=a['optical'] not in direct_a,target_new_rgbd=b['optical'] not in direct_b,
            agreeing_seed_count=len(good),source_to_target=f,target_to_source=rev))
    st['retained_pairs']=len(edges)
    save(out,dict(schema=1,kind='offline_odometry_transport_not_graph_constraints',manifest_sha256=direct['manifest_sha256'],
        native_packet_sha256=bank.hexdigest(),sensor_sha256=sensors.hexdigest(),config_sha256=direct['config_sha256'],
        parent_geometry_sha256=digest(geometry),policy_sha256=digest(Path(__file__)),direct_seed_count=len(seeds),
        rule='Unregistered endpoints only, same exposure time, later than both seed photos; max 45s / .75m sampled travel / 25deg sampled turn per source; source content, sessions and calibration bound. Fit no poses. Broad bidirectional depth including multi-normal support, reject pixel-identical direct pairs and deduplicate accepted pairs; prefer nearest seed in time, reject disagreeing passing seeds. Terminal seed availability is NOT proven online.',
        funnel=dict(st),chosen_seed_counts=dict(chosen_seeds),transported_pairs=edges))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('clip','packets','geometry','config','out'):p.add_argument(arg,type=Path)
    run(**vars(p.parse_args()))

"""Scoring only: upper funnel for physical split/join opportunities in frozen real camera pairs.

This never generates predictions. It runs only on complete sealed bidirectional
banks and existing registrations. A shared physical object/label and overlapping
depth samples are prerequisites, NOT proof of a visible 3D connector or gap.
"""
import argparse
from collections import Counter,defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np

import registered_object_support as reg
import peer_boundary_replay as runner


def partitions(masks,gt):
    """Return GT-visible roster, clean per-object regions and mixed region pairs.

    Unknown sites do not vote; generic structure (zero) counts against purity.
    Require a majority known measurement to avoid classifying unjudged outlines.
    """
    visible={int(k):int(n) for k,n in zip(*np.unique(gt[gt>0],return_counts=True)) if n>=12}
    clean=defaultdict(list);mixed=defaultdict(list)
    for k,m in masks.items():
        known=gt[m&(gt>=0)]
        if len(known)<max(12,.50*m.sum()):continue
        ids,counts=np.unique(known,return_counts=True)
        substantial=[(int(i),int(n)) for i,n in zip(ids,counts)
                     if i in visible and n>=max(12,.10*visible[i])]
        for i,n in substantial:
            if n>=.8*len(known):clean[i].append(k)
        for (i,n),(j,v) in combinations(substantial,2):
            if min(n,v)>=.15*len(known) and n+v>=.70*len(known):mixed[i,j].append(k)
    return visible,clean,mixed


def camera_map(src,dst,T):
    """Nearest projected source per receiver sample, tested against receiver depth."""
    z,k=src;depth,K=dst
    valid=np.isfinite(z)&(z>.18)&(z<7.);y,x=np.nonzero(valid);v=z[y,x]
    q=np.column_stack(((x-k[0,2])*v/k[0,0],(y-k[1,2])*v/k[1,1],v))@T[:3,:3].T+T[:3,3]
    ok=q[:,2]>.18;zq=q[ok,2];pix=(y[ok]*z.shape[1]+x[ok])
    u=np.rint(K[0,0]*q[ok,0]/zq+K[0,2]).astype(int)
    w=np.rint(K[1,1]*q[ok,1]/zq+K[1,2]).astype(int)
    ok=(u>=0)&(u<depth.shape[1])&(w>=0)&(w<depth.shape[0])
    ix=w[ok]*depth.shape[1]+u[ok];pix=pix[ok];zq=zq[ok]
    order=np.lexsort((zq,ix));unique,at=np.unique(ix[order],return_index=True)
    selected=order[at];actual=depth.ravel()[unique]
    keep=np.isfinite(actual)&(actual>.18)&(actual<7.)&(np.abs(actual-zq[selected])<=.025+.010*zq[selected])
    return pix[selected[keep]],unique[keep]


def distinct(a,b):return (a&b).sum()<=.08*min(a.sum(),b.sum())


def cases(tgt,src):
    tm,tv,tc,tx=tgt;pm,pv,pc,_=src
    visible=sorted(tv.keys()&pv.keys())
    for i,j in combinations(visible,2):
        receive=tx.get((i,j),());compatible=[]
        for k in receive:
            for a in pc.get(i,()):
                for b in pc.get(j,()):
                    if distinct(pm[a],pm[b]):compatible.append(((k,k),(a,b),(i,j)))
        yield 'split',(i,j),bool(receive),compatible
    for i in visible:
        receive=[(a,b) for a,b in combinations(tc.get(i,()),2) if distinct(tm[a],tm[b])]
        compatible=[((a,b),(c,c),(i,i)) for a,b in receive for c in pc.get(i,())]
        yield 'join',(i,),bool(receive),compatible


def grade_suite(clip,geometry,suite):
    m=runner.read(clip/'manifest.json');tr=runner.read(geometry);seal=runner.read(suite/'sealed.json')
    names={int(i):s for i,s in m['evaluation']['instances'].items()}
    if reg.digest(clip/'manifest.json')!=tr['manifest_sha256']:raise ValueError('Different clip')
    order=sorted((r['stamp_ns'],ro,r['path']) for ro,rr in m['robots'].items() for r in rr)
    allowed={p for _,_,p in order};rows={r:[p for _,rr,p in order if rr==r] for r in m['robots']}
    hd=hashlib.sha256();ground={};truth_bank=clip/'evaluation/rasters.json'
    if 'rasters_sha256' in m['evaluation']:
        if reg.digest(truth_bank)!=m['evaluation']['rasters_sha256']:raise ValueError('Bad label seal')
        ground=runner.read(truth_bank)
    th=hashlib.sha256()
    for _,_,p in order:
        hd.update(bytes.fromhex(reg.digest(clip/p)))
        h=reg.digest(clip/'evaluation'/p);th.update(bytes.fromhex(h))
        if ground and ground[p]!=h:raise ValueError('Changed label bank')
    pairs=tr['terminal_direct_pairs'];directions={}
    for e in pairs:
        s,t=e['source'],e['target'];T=np.asarray(e['T'])
        if (s not in allowed or t not in allowed or Path(s).parent==Path(t).parent or
            (e['id'],t,s) in directions):raise ValueError('Unrelated or duplicate pair')
        directions[e['id'],t,s]=T;directions[e['id'],s,t]=np.linalg.inv(T)
    @lru_cache(maxsize=64)
    def frame(p):
        with np.load(clip/'evaluation'/p,allow_pickle=False) as g,np.load(clip/p,allow_pickle=False) as s:
            gt=g['labels'];step=m['evaluation']['stride'];z=s['depth'][::step,::step];k=s['K'].copy();k[:2]/=step
            if z.shape!=gt.shape or any(int(i) not in names for i in np.unique(gt) if i>0):raise ValueError('Unregistered labels')
            return (z,k),s['T_local_camera'],gt
    res={};wanted_names={s for s in names.values() if s.endswith(('potting_crate','watering_can','terracotta_0','terracotta_1','terracotta_2'))}
    for basis in ('masks','ownership'):
        arm=basis+'-peer-none';root=suite/arm;pr=runner.read(root/'prediction.json');targets={t for _,t,_ in directions}
        if (reg.digest(root/'prediction.json')!=seal[arm] or pr['manifest_sha256']!=tr['manifest_sha256']
            or pr['geometry_sha256']!=reg.digest(geometry) or pr['source_hashes']['sensors']!=hd.hexdigest()
            or pr['source_counts']['output']!=len(order) or pr['basis']!=basis or pr['reference']!='peer'
            or pr['witness']!='strict' or pr['challenge']!='none' or set(pr['target_files'])!=targets
            or set((e['pair'],e['target'],e['peer']) for e in pr['directions'])!=set(directions)):
            raise ValueError('Expected paired real-source and sealed registrations')
        @lru_cache(maxsize=64)
        def bank(p):
            path=root/'targets'/p
            if reg.digest(path)!=pr['target_files'][p]:raise ValueError('Unsealed region bank')
            with np.load(path,allow_pickle=False) as d:
                gt=frame(p)[2];ms=np.unpackbits(d['bits'],axis=-1,count=int(d['width'])).astype(bool)
                ks=list(map(str,d['keys']))
                if ms.shape!=(len(ks),*gt.shape) or len(ks)!=len(set(ks)):raise ValueError('Wrong masks')
                masks=dict(zip(ks,ms))
                return (masks,*partitions(masks,gt))
        out={};stat=defaultdict(Counter);entities=defaultdict(set);rels=defaultdict(set);focus=defaultdict(Counter)
        stages=('both_visible','receiver_pattern','both_patterns','registered_support','later_independent_gt_visible','kernel_seed_exact_keys')
        for (eid,t,s),T in directions.items():
            target,peer=bank(t),bank(s);tc,pose,tg=frame(t);sc,_,sg=frame(s)
            source_ix,target_ix=camera_map(sc,tc,T);tgix=tg.ravel()[target_ix];sgix=sg.ravel()[source_ix]
            tests=runner.later_window(rows[Path(t).parts[0]],t,s)
            lat=[frame(p)[2] for p in tests if reg.different(pose,frame(p)[1])]
            lv=[{int(i) for i,n in zip(*np.unique(x[x>0],return_counts=True)) if n>=12} for x in lat]
            seeds={(a['kind'],tuple(sorted(a['target_keys'])),tuple(sorted(a['peer_keys'])))
                   for a in pr['hypotheses'] if a['pair']==eid and a['target']==t and a['peer']==s}
            support_cache={}
            def projected(a,b,i):
                key=a,b,i
                if key not in support_cache:
                    same=(sgix==i)&(tgix==i)&target[0][a].ravel()[target_ix]&peer[0][b].ravel()[source_ix]
                    support_cache[key]=same.sum()>=12
                return support_cache[key]
            for kind,labels,local,opts in cases(target,peer):
                nameset=tuple(names[i] for i in labels);arch=sum(v.startswith('architecture/') for v in nameset)
                group='architecture' if arch==len(nameset) else 'furnishings' if not arch else 'mixed_architecture_furnishing'
                supported=[(a,b,ii) for a,b,ii in opts if all(projected(x,y,i) for x,y,i in zip(a,b,ii))]
                exact=any((kind,tuple(sorted(set(a))),tuple(sorted(set(b)))) in seeds for a,b,_ in supported)
                flags=(True,local,bool(opts),bool(supported),bool(supported) and any(set(labels)<=l for l in lv),exact)
                for stage,on in zip(stages,flags):
                    if not on:continue
                    for typ in ('all',group):
                        idx=kind,typ,stage;stat[kind,typ][stage]+=1;entities[idx].update(nameset);rels[idx].add(nameset)
                    for name in set(nameset)&wanted_names:focus[kind,name][stage]+=1
        for kind in ('split','join'):
            out[kind]={typ:{stage:dict(directed_opportunities=stat[kind,typ][stage],distinct_relations=len(rels[kind,typ,stage]),
                                           distinct_gt_ids=len(entities[kind,typ,stage])) for stage in stages}
                       for typ in ('all','furnishings','architecture','mixed_architecture_furnishing')}
            out[kind]['later_eligible_names']=sorted(entities[kind,'all','later_independent_gt_visible'])
            out[kind]['interest_objects']={n:{s:focus[kind,n][s] for s in stages} for n in sorted(wanted_names)}
        res[basis]=dict(prediction_sha256=seal[arm],**out)
        bank.cache_clear()
    return dict(pairs=len(pairs),directed_pairs=len(directions),manifest_sha256=tr['manifest_sha256'],
                geometry_sha256=reg.digest(geometry),all_labels_sha256=th.hexdigest(),schemas=res)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--cohort',nargs=4,action='append',required=True,
        metavar=('NAME','CLIP','GEOMETRY','STRICT_SUITE'));p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();out={}
    for name,c,g,s in a.cohort:
        if name in out:raise ValueError('Duplicate cohort')
        out[name]=grade_suite(Path(c),Path(g),Path(s))
    reg.save(a.out,dict(evaluator_sha256=reg.digest(Path(__file__)),cohorts=out,
        method='Oracle diagnostic only, never input to estimator. One GT object (join) or unordered GT pair (split) per distinct directed registration. Visibility >=12 judged samples in both frames. Regions >=50% known; generic zero penalizes purity. Eligible part covers >=12 and >=10% of visible GT instance. Clean >=80% known purity. Mixed two constituents each >=15% known mask sites and together >=70%. Separate masks overlap <=8% of smaller area. Both-pattern means partition compatibility, NOT DINO similarity or physical gap/connector. Reprojection uses estimated registrations, nearest-source z-buffer, receiver depth tolerance .025+.010*z; >=12 distinct correctly labelled samples on EACH target part in same mask combination. Later means named instances still visible (>=12 sites) together in an independent eligible camera pose within identical next 8/60s window, not proven bridge reobservation. Kernel seed exact keys is a separate branch after registered_support. Screen captures and GT entities are not independent samples.'))

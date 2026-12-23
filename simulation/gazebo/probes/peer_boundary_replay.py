"""Reversible peer boundary edits on frozen camera evidence, not a shared-ID publisher.

Run predict before exposing predictions to grade_peer_boundaries. Compare the
same target and later measurements with a registered peer, a previous local
capture, or intentionally wrong geometry. The terminal registration graph is
an offline diagnostic; it must not be reported as a live alignment experiment.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np

import registered_object_support as reg


def read(path):
    return json.loads(path.read_bytes())


def stamp(rel):
    return int(Path(rel).stem)


def unit(v):
    v=np.asarray(v,np.float32)
    if not v.ndim==1 or not np.isfinite(v).all():return None
    norm=np.linalg.norm(v)
    return v/norm if norm>1e-6 else None


def token_indices(meta, grid, step, token_shape):
    """Map sensor samples to the actual DINO letterbox (not a resized square camera)."""
    gh,gw=token_shape
    h,w=grid
    if (h,w)!=tuple((meta[k]+step-1)//step for k in ('orig_h','orig_w')):
        raise ValueError('Wrong DINO image shape')
    y,x=np.ogrid[:h,:w]
    u=((x*step*meta['scale_x']+meta['offset_x'])/meta['patch_size']).astype(int)
    v=((y*step*meta['scale_y']+meta['offset_y'])/meta['patch_size']).astype(int)
    if np.any(u<0) or np.any(v<0) or np.any(u>=gw) or np.any(v>=gh):raise ValueError('Invalid DINO padding')
    return v*gw+u


def pooled(tokens,indices,mask):
    ids,weights=np.unique(indices[mask],return_counts=True)
    if len(ids)<2:return None
    return unit(weights.astype(np.float32) @ tokens[ids])


def previous_local(rows, rel, pose):
    """One reference in both arms. Never use a later frame to propose an edit."""
    earlier=[p for p in rows if 0<stamp(rel)-stamp(p)<=50_000_000_000]
    return next((p for p in reversed(earlier) if reg.different(pose(rel),pose(p))),None)


def later_window(rows,target,peer):
    cutoff=max(stamp(target),stamp(peer))
    return [p for p in rows if cutoff<stamp(p)<=cutoff+60_000_000_000][:8]


def verdict(outcomes):
    # Contradiction wins even when there was an earlier confirmation.
    if 'contradicted' in outcomes:return 'withdrawn'
    if 'confirmed' in outcomes:return 'confirmed'
    return 'pending'


def exact_signature(row):
    return (row['kind'],tuple(sorted(row['target_keys'])))


def exclusive(rows,compatible=None):
    """Older and asynchronous edges can propose the same or conflicting edits.

    Abstain if the same receiver keys have incompatible proposed memberships,
    or a later witness contradicted that candidate in another pair. Never vote
    by repeated views or let two edits consume the same receiver object.
    """
    groups=defaultdict(list)
    for r in rows:groups[exact_signature(r)].append(r)
    active={k for k,rr in groups.items()
            if any(r['state']=='confirmed' for r in rr) and not any(r['state']=='withdrawn' for r in rr)}
    bykey=Counter(t for _,ks in active for t in ks)
    chosen=[]
    for k in sorted(active):
        if any(bykey[t]!=1 for t in k[1]):continue
        rr=[r for r in groups[k] if r['state']=='confirmed']
        if all(r['evidence_sha256']==rr[0]['evidence_sha256'] or
               (compatible and compatible(rr[0],r)) for r in rr[1:]):
            chosen.append(rr[0])
    return chosen


class Cameras:
    def __init__(self,clip,native,local,basis):
        self.clip=clip; self.native=native; self.local=local; self.basis=basis

    @lru_cache(maxsize=128)
    def pose(self,rel):
        with np.load(self.clip/rel,allow_pickle=False) as sensor:return sensor['T_local_camera']

    @lru_cache(maxsize=12)
    def frame(self,rel):
        from peer_boundary_geometry import Frame,Region
        with (np.load(self.clip/rel,allow_pickle=False) as s,
              np.load(self.native/'features'/rel,allow_pickle=False) as f,
              np.load(self.native/'control/proposals'/rel,allow_pickle=False) as p,
              np.load(self.local/'rasters'/rel,allow_pickle=False) as loc):
            if any(int(a['stamp_ns'])!=stamp(rel) for a in (s,f,p,loc)):raise ValueError('Unpaired capture')
            step=int(p['step']); own=loc['owners']
            z=s['depth'][::step,::step].copy()
            if own.shape!=z.shape:raise ValueError('incompatible capture grids')
            k=s['K'].copy(); k[:2]/=step
            valid=np.isfinite(z)&(z>.18)&(z<7.)
            regs=[]
            if self.basis=='masks':
                masks=np.unpackbits(p['bits'],axis=-1,count=int(p['width'])).astype(bool)
                descriptors=f['dino'];qualities=f['quality']
                if len(masks)!=len(descriptors) or len(masks)!=len(qualities):raise ValueError('DINO proposal mismatch')
                # All measured proposals have independently recorded descriptors, including
                # complementary RGB-D proposals; sensor file "bits" alone is not this bank.
                for i,(m,vec,quality) in enumerate(zip(masks,descriptors,qualities)):
                    if quality<=0 or np.count_nonzero(m&valid)<12:continue
                    desc=unit(vec)
                    if desc is not None:regs.append(Region('mask:'+str(i),m&valid,desc))
            else:
                # Tentative suggestions are shapes, not extra votes; coalesce the two signs
                # of the same source name, and never import a peer's name into this frame.
                names=tuple(map(str,loc['local_ids']))
                slots=np.where(own>0,own,np.where(own < -1,-own-1,0))
                tokens=f['tokens'];meta=json.loads(str(f['meta']))
                ii=token_indices(meta,z.shape,step,tokens.shape[:2]);flat=tokens.reshape(-1,tokens.shape[-1])
                for slot,n in zip(*np.unique(slots[valid],return_counts=True)):
                    if slot==0 or n<12:continue
                    mask=(slots==slot)&valid; desc=pooled(flat,ii,mask)
                    if desc is not None:regs.append(Region(reg.local_name(slot,names),mask,desc))
            return Frame(stamp(rel),z,k,s['T_local_camera'],tuple(regs))


def sealed_banks(clip,native,local,tr,receipt):
    """Hash the *whole* local/control population, not just captures with good peer proposals."""
    m=read(clip/'manifest.json')
    order=sorted((f['stamp_ns'],r,f['path']) for r,rows in m['robots'].items() for f in rows)
    native_record=read(native/'record.json')
    if not (reg.digest(clip/'manifest.json')==tr['manifest_sha256']==receipt['manifest_sha256']==native_record['manifest_sha256']
            and reg.digest(native/'record.json')==receipt['native_record_sha256']
            and receipt['input_output']['shared_inputs']['ordered_content_sha256']==tr['native_packet_sha256']):
        raise ValueError('Unrelated camera registration, local or native evidence')
    hs={};ns={}
    for k,root in [('sensors',clip),('features',native/'features'),('proposals',native/'control/proposals'),('output',local/'rasters')]:
        h=hashlib.sha256(); n=0
        for i,(_,_,rel) in enumerate(order):
            if not (root/rel).is_file():
                if k=='sensors':raise ValueError('Missing source camera frame')
                continue
            sig=reg.digest(root/rel)
            if k=='sensors' and sig!=native_record['input_sha256'][i]:raise ValueError('Changed sensor data')
            h.update(bytes.fromhex(sig));n+=1
        hs[k]=h.hexdigest();ns[k]=n
        if k!='features' and receipt['input_output'][k]!=dict(ordered_content_sha256=hs[k],identical_npz=n):
            raise ValueError('Local input mismatch: '+k)
    return m,hs,ns


def mask_digest(masks):
    h=hashlib.sha256()
    for m in masks:h.update(np.ascontiguousarray(m,dtype=np.uint8).tobytes())
    return h.hexdigest()


def wrong_transform(t):
    """Repeatable deliberately incorrect registration, same images and compute budget."""
    a=.52; c,s=np.cos(a),np.sin(a)
    bad=np.array([[c,0,s,.85],[0,1,0,.1],[-s,0,c,0],[0,0,0,1.]])
    return bad@t


def predict(clip,native,local,geometry,receipt,basis,ref,out,challenge='none',witness='strict'):
    import peer_boundary_geometry as kernel
    if witness=='measured':
        import peer_boundary_witness as validator
    else:
        validator=kernel
    tr=read(geometry); rr=read(receipt)
    m,pins,ns=sealed_banks(clip,native,local,tr,rr)
    out.mkdir(exist_ok=False,parents=True);(out/'masks').mkdir();(out/'targets').mkdir();(out/'witnesses').mkdir()
    frames=Cameras(clip,native,local,basis)
    rows={r:sorted((f['path'] for f in fs if (local/'rasters'/f['path']).is_file()),key=stamp)
          for r,fs in m['robots'].items()}
    start=time.perf_counter(); ledger=[];targets=set();stats=Counter();events=[]
    original_roi={}; kernel_ms=[];propose_cache={}; target_seals={}
    geometry_keys={'terminal_direct_pairs','transported_pairs'}.intersection(tr)
    if len(geometry_keys)!=1:raise ValueError('Specify either direct OR transported registrations')
    geometry_mode=geometry_keys.pop()
    for e in sorted(tr[geometry_mode],key=lambda x:x['id']):
        for rev in (False,True):
            p,t=e['source'],e['target'];T=np.asarray(e['T'],float)
            if rev:p,t=t,p;T=np.linalg.inv(T)
            if p==t or Path(p).parent==Path(t).parent:raise ValueError('Not a direct peer pair')
            targets.add(t); robot=Path(t).parts[0]; cp=p
            if ref=='local':
                cp=previous_local(rows[robot],t,frames.pose)
                if cp is not None:T=np.linalg.inv(frames.pose(t))@frames.pose(cp)
            elif ref=='sham':T=wrong_transform(T)
            event=dict(pair=e['id'],target=t,peer=p,reference=cp,proposals=0)
            if geometry_mode=='transported_pairs':event['seed']=e['seed_id']
            events.append(event)
            target=frames.frame(t)
            if challenge!='none':
                from peer_boundary_challenge import inject
                target=inject(target,challenge)
                if target is None:stats['challenge_not_applicable']+=1;continue
            if t not in target_seals:
                # Preserve the entire *unedited* target partition for an independent scorer.
                base=np.array([v.mask for v in target.regions],dtype=bool).reshape((-1,*target.depth_m.shape))
                fn=out/'targets'/t;fn.parent.mkdir(exist_ok=True,parents=True)
                with fn.open('xb') as fd:np.savez_compressed(fd,bits=np.packbits(base,axis=-1),width=base.shape[-1],
                                                            keys=np.asarray([v.key for v in target.regions],dtype=str))
                target_seals[t]=reg.digest(fn)
            if cp is None:stats['missing_earlier_independent_local_reference']+=1;continue
            key=(t,cp,T.tobytes())
            if key not in propose_cache:
                now=time.perf_counter();counter=Counter()
                proposals=kernel.propose(target,frames.frame(cp),T,stats=counter)
                kernel_ms.append((time.perf_counter()-now)*1000)
                propose_cache[key]=(proposals,counter)
            proposals,counter=propose_cache[key]
            stats.update(counter);event['proposals']=len(proposals)
            if not proposals:continue
            lookup={r.key:r.mask for r in target.regions}
            later=later_window(rows[robot],t,p)
            for prop in proposals:
                before=[lookup[k] for k in prop.target_keys]
                sides=tuple(prop.sides);w=np.asarray(prop.witness,dtype=bool)
                masks=tuple(before)+sides+(w,)
                sig=mask_digest(masks); path=out/'masks'/(sig+'.npz')
                if not path.exists():
                    with path.open('xb') as fd:np.savez_compressed(fd,before=before,sides=sides,bridge=w)
                xyz=np.ascontiguousarray(prop.witness_xyz,dtype='<f8')
                xyz_sig=hashlib.sha256(xyz.tobytes()).hexdigest()
                xyz_path=out/'witnesses'/(xyz_sig+'.npy')
                if not xyz_path.exists():
                    with xyz_path.open('xb') as fd:np.save(fd,xyz,allow_pickle=False)
                status=[(z,validator.verify(prop,target,frames.frame(z))) for z in later]
                ledger.append(dict(target=t,peer=p,reference=cp,pair=e['id'],kind=prop.kind,
                                   target_keys=list(prop.target_keys),peer_keys=list(prop.peer_keys),evidence_sha256=sig,
                                   witness_xyz_sha256=xyz_sig,evidence=prop.evidence,
                                   state=verdict([v for _,v in status]),later=status))
                original_roi[sig]=reg.digest(path)
    def compatible(a,b):
        if a['kind']=='join':return True # same target keys; no commitment to a common unmeasured surface
        def sides(row):
            with np.load(out/'masks'/(row['evidence_sha256']+'.npz'),allow_pickle=False) as pack:return pack['sides']
        ma,mb=sides(a),sides(b)
        iou=lambda x,y: (x&y).sum()/max(1,(x|y).sum())
        return max(min(iou(x,y) for x,y in zip(ma,order)) for order in (mb,mb[::-1]))>=.5
    applied=[r for t in sorted(targets) for r in exclusive([row for row in ledger if row['target']==t],compatible)]
    manifest=dict(basis=basis,reference=ref,challenge=challenge,witness=witness,source_hashes=pins,source_counts=ns,
       sealed_local_receipt=reg.digest(receipt),geometry_sha256=reg.digest(geometry),manifest_sha256=rr['manifest_sha256'],
       kernel_sha256=reg.digest(Path(kernel.__file__)),validator_sha256=reg.digest(Path(validator.__file__)),
       runner_sha256=reg.digest(Path(__file__)),
       geometry_mode=geometry_mode,estimated_geometry=('accepted terminal direct constraints' if geometry_mode=='terminal_direct_pairs'
           else 'odometry transport from an accepted terminal constraint; NOT an additional loop')+'; offline, no simulator pose',
       targets=sorted(targets),directions=events,stats=dict(stats),hypotheses=ledger,
       applied=applied,mask_files=original_roi,target_files=target_seals,seconds=time.perf_counter()-start,
       proposal_kernel_ms=(dict(median=float(np.median(kernel_ms)),p95=float(np.percentile(kernel_ms,95))) if kernel_ms else None))
    reg.save(out/'prediction.json',manifest)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('clip','native','local','geometry','receipt','out'):p.add_argument(a,type=Path)
    p.add_argument('--basis',choices=('ownership','masks'),required=True)
    p.add_argument('--ref',choices=('peer','local','sham'),required=True)
    p.add_argument('--challenge',choices=('none','under','over'),default='none')
    p.add_argument('--witness',choices=('strict','measured'),default='strict')
    predict(**vars(p.parse_args()))

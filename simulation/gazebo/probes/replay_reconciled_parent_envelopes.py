"""Causal reconciliation experiment; source-local paint, not a map/graph update.

Pre-registered transfer: start with the frozen guarded-unclaimed envelope
predictions, so every changed site was previously blank or unassigned. Use
prior native-positive mask support at distinct estimated poses to resolve
competing identities; uncertain evidence never becomes an anchor. Every
decision is made afresh. No labels or world poses are read during prediction.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from replay_blank_parent_envelopes import color_signature, competing_parts
from replay_local_parents import clip_order, digest, load_capture
from collab_local_parents import _different, _extract, _match


@dataclass
class Anchor:
    name: str
    shape: object
    pose: np.ndarray
    stamp: int


class Reconciler:
    def __init__(self):
        self.anchors = []
        self.calibration = None

    def choose(self, region, positives, raw, names, pose):
        """Return (reuse/new/abstain, name), using only already measured poses."""
        hits = defaultdict(list)
        for a in self.anchors:
            if not _different(a.pose,pose):
                continue
            match = _match(region.shape,a.shape)
            if match and match[1]>=.58 and match[2]>=.75 and match[3] is not None and match[3]>=.87:
                hits[a.name].append(a)
        if len(hits)!=1:
            return ('abstain',None) if hits or positives else ('new',None)
        name,anchors = next(iter(hits.items()))
        if any(other!=name for other in positives):
            return 'abstain',None
        # If this ID is visible somewhere else, its prior continuity does not
        # authorize transferring another object's foreground pixels into it.
        slot = names.index(name)+1 if name in names else 0
        if slot and np.count_nonzero((raw==slot)&~region.pixels) > .22*np.count_nonzero(raw==slot):
            return 'abstain',None
        independent = any(_different(a.pose,b.pose) for i,a in enumerate(anchors) for b in anchors[i+1:])
        if independent or name in positives:
            return 'reuse',name
        return 'abstain',None

    def observe(self,frame,raw,ids,base,palette,masks,step):
        stamp,cal=frame['stamp_ns'],frame['calibration_id']
        if cal!=self.calibration:self.anchors.clear()
        self.calibration=cal
        self.anchors=[a for a in self.anchors if 0<stamp-a.stamp<=90_000_000_000]
        pose=frame['T_local_camera']; z=frame['depth'][::step,::step]; rgb=frame['rgb'][::step,::step]
        regs=_extract(raw,ids,masks,np.ascontiguousarray(z,np.float32),frame['K'],pose,step,(),allow_blank=True)
        lab=cv2.cvtColor(rgb,cv2.COLOR_BGR2LAB)
        good=[r for r in regs if not competing_parts(r,regs,lab)]
        for r in good:r.shape.descriptor=color_signature(rgb,r.pixels)
        native_names=list(map(str,ids)) if len(ids) else [str(i) for i in range(1,int(np.abs(raw).max(initial=0))+1)]
        names=list(map(str,palette)) if len(palette) else native_names.copy()
        unique,count=np.unique(raw[raw>0],return_counts=True)
        totals=dict(zip(unique,count)); source_slots={i+1:s for i,s in enumerate(native_names)}
        counts=Counter(); claims=[]
        changed=(raw!=base)
        if np.any(changed & ((raw>0)|(raw< -1)|(base<=0))):
            raise ValueError('Substrate must preserve all existing positive and tentative owners')
        # Bind immutable substrate output to its current measured envelope.
        for slot in np.unique(base[changed]):
            if not names[slot-1].startswith('experiment:measured-envelope:'):
                raise ValueError('Unexpected substrate namespace')
            sites=changed & (base==slot)
            # A clipped/unresolved intersection is not evidence that the whole
            # object matches. Require unique current silhouette support.
            matches=[r for r in good if np.count_nonzero(sites&r.pixels)>=.94*sites.sum()
                     and np.count_nonzero(sites&r.pixels)>=.24*r.area]
            if len(matches)!=1:
                claims.append((sites,'abstain',None));continue
            r=matches[0]
            u,n=np.unique(raw[r.pixels & (raw>0)],return_counts=True)
            positives={source_slots[k] for k,nk in zip(u,n) if nk>=6}
            status,name=self.choose(r,positives,raw,native_names,pose)
            claims.append((sites,status,name))
        demand=Counter(n for _,status,n in claims if status=='reuse'); result=base.copy()
        for sites,status,name in claims:
            if status=='reuse' and demand[name]>1:status='abstain'
            counts[status+'_components']+=1
            counts[status+'_sites']+=int(sites.sum())
            if status=='abstain':result[sites]=raw[sites]
            if status=='reuse':
                if name not in names:names.append(name)
                result[sites]=names.index(name)+1
        # Only unmodified native positives can seed later views. Never learn
        # from a previous alias, a synthetic ID, or tentative consensus.
        for r in good:
            u,n=np.unique(raw[r.pixels & (raw>0)],return_counts=True)
            if not len(n):continue
            j=int(n.argmax()); k=int(u[j])
            if n[j]<max(7,.55*r.area,.78*totals[k]) or n.sum()-n[j]>.1*r.area:continue
            key=source_slots[k]
            # At most one anchor per local ID per capture and cap persistent
            # state; repeated unchanged viewpoints confer no additional vote.
            if any(a.name==key and not _different(a.pose,pose) for a in self.anchors):continue
            self.anchors.append(Anchor(key,r.shape,pose.copy(),stamp))
            counts['native_anchors']+=1
        self.anchors=self.anchors[-128:]
        return result,names,counts


def predict(clip,native,control,substrate,out):
    source=json.loads((native/'record.json').read_bytes()); order=clip_order(json.loads((clip/'manifest.json').read_bytes()))
    if source['manifest_sha256']!=digest(clip/'manifest.json') or len(order)!=len(source['input_sha256']):
        raise ValueError('Clip / stock mismatch')
    root=out/'reconciled';out.mkdir(exist_ok=False);root.mkdir()
    states={};counts=Counter();ms=[];journal=[]
    hashers={n:hashlib.sha256() for n in ('native_shared_input','native_raster','proposals','guarded_raster','prediction')}
    for i,(stamp,r,p) in enumerate(order):
        if digest(clip/p)!=source['input_sha256'][i]:raise ValueError('Sensor digest mismatch')
        packet=control/'shared_inputs'/p;hashers['native_shared_input'].update(bytes.fromhex(digest(packet)))
        with np.load(clip/p,allow_pickle=False) as sensor:f=load_capture(control/'shared_inputs',r,stamp,sensor)
        key=r,f['session_id']
        if not f['integration_allowed']:
            states.pop(key,None);continue
        paths={'native_raster':control/'rasters'/p,'proposals':native/'control/proposals'/p,'guarded_raster':substrate/'rasters'/p}
        for k,path in paths.items():hashers[k].update(bytes.fromhex(digest(path)))
        with np.load(paths['native_raster'],allow_pickle=False) as a,np.load(paths['proposals'],allow_pickle=False) as b,np.load(paths['guarded_raster'],allow_pickle=False) as c:
            if any(int(obj['stamp_ns'])!=stamp for obj in (a,b,c)):raise ValueError('Timestamp mismatch')
            raw,ids,base,pal=a['owners'],a['local_ids'],c['owners'],c['local_ids']
            m=np.unpackbits(b['bits'][:96],axis=-1,count=int(b['width'])).astype(bool)
            track=states.setdefault(key,Reconciler());t=time.perf_counter()
            owners,names,stats=track.observe(f,raw,ids,base,pal,m,int(b['step']))
            ms.append(1000*(time.perf_counter()-t));counts.update(stats)
        if not np.array_equal(owners[(raw>0)|(raw< -1)],raw[(raw>0)|(raw< -1)]):raise AssertionError('Changed native sites')
        journal.append(dict(stamp=stamp,robot=r,aliases={},diagnostics=dict(stats)))
        path=root/'rasters'/p;path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as fd:np.savez_compressed(fd,owners=owners,local_ids=np.asarray(names,str),stamp_ns=stamp)
        hashers['prediction'].update(bytes.fromhex(digest(path)))
    upstream=json.loads((substrate.parent/'receipt.json').read_bytes())
    if upstream['shared_payloads_sha256']!=hashers['native_shared_input'].hexdigest():raise ValueError('Substrate / control mismatch')
    (root/'journal.json').write_text(json.dumps(journal))
    (out/'receipt.json').write_text(json.dumps(dict(manifest_sha256=source['manifest_sha256'],digests={k:v.hexdigest() for k,v in hashers.items()},
        predictor_sha256=digest(Path(__file__)),counts=counts,additional_kernel_ms=dict(n=len(ms),median=float(np.median(ms)),p95=float(np.percentile(ms,95)))),
        indent=2,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('action',choices=['predict','grade'])
    p.add_argument('clip',type=Path);p.add_argument('control',type=Path);p.add_argument('out',type=Path)
    p.add_argument('--native',type=Path);p.add_argument('--substrate',type=Path);p.add_argument('--report',type=Path)
    a=p.parse_args()
    if a.action=='predict':
        if not a.native or not a.substrate:p.error('Need --native and --substrate (guarded-unclaimed)')
        predict(a.clip,a.native,a.control,a.substrate,a.out)
    else:
        if not a.report:p.error('Need --report')
        from replay_local_parents import grade
        grade(a.clip,a.control,a.out,['reconciled'],a.report)

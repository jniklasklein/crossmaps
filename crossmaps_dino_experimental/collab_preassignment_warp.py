"""One-step local *segment* association prior, before allocation or entity birth.

Seeds are actual fused depth samples from one accepted capture, including
segments with no entity yet. The warp only proposes an existing segment for
a fresh, independently measured mask. It never writes pixels, creates map
geometry, or counts as an additional identity/closure observation.
"""
from collections import Counter

import cv2
import numpy as np

from collab_frame_warp import warp_labels


class PreassignmentWarp:
    def __init__(self, *, step=4, max_gap_s=1.25, disjoint_birth_veto=True):
        if not (type(step) is int and 1 <= step <= 8 and 0 < max_gap_s <= 12):
            raise ValueError('invalid preassignment warp bounds')
        self.step, self.max_gap_s = step, max_gap_s
        self.disjoint_birth_veto=disjoint_birth_veto
        self.prev = None
        self.tracks = {}
        self.foot_ids = {}
        self.next_foot_id = 1

    def begin(self, z, K, T, stamp, calibration):
        self.counts = Counter()
        self.warped = None
        self.current = (z[::self.step,::self.step], np.array(K, dtype=float), np.array(T, dtype=float),
                        int(stamp), str(calibration), z.shape)
        depth, k, t, ns, cal, shape = self.current
        k[:2] /= self.step
        prior, self.prev = self.prev, None  # failed/rejected captures must not commit new seeds
        if prior is not None:
            pz, pk, pt, pn, pc, ps, seed = prior
            if not (0 < ns-pn <= self.max_gap_s*1e9 and cal == pc and ps == shape and np.allclose(pk,k)):
                self.counts['resets'] += 1
                self.tracks.clear()
            else:
                self.warped = warp_labels(seed, pz, pk, pt, depth, k, t)
                self.counts['eligible_frame_pairs'] += 1
        return self

    def commit(self, uu, vv, sids):
        """A narrow depth-consistent footprint around measured points, never a display mask."""
        z,k,t,ns,cal,shape = self.current
        seed=np.zeros(z.shape,np.int32)
        if len(uu)!=len(sids) or len(vv)!=len(sids):
            self.counts['no_measured_seed'] += 1
            return
        u=np.asarray(uu);v=np.asarray(vv);sids=np.asarray(sids)
        # All fleet captures use a regular optical grid. Never snap off-grid
        # evidence across a depth edge when using a non-divisible input stride.
        use=(sids>0)&(u%self.step==0)&(v%self.step==0)
        x,y=u[use]//self.step,v[use]//self.step
        seed[y,x]=sids[use]
        if len(x):
            dist,nearest=cv2.distanceTransformWithLabels((seed==0).astype(np.uint8),
                cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
            id_lut=np.zeros(nearest.max()+1,np.int32)
            depth_lut=np.zeros(id_lut.shape,np.float32)
            id_lut[nearest[y,x]]=seed[y,x]; depth_lut[nearest[y,x]]=z[y,x]
            close=(dist<=2.25)&np.isfinite(z)&(z>0)&(np.abs(depth_lut[nearest]-z)<=.018+.006*z)
            seed=np.where(close,id_lut[nearest],0).astype(np.int32)
        self.prev=z.copy(),k,t,ns,cal,shape,seed
        self.counts['seed_sites'] = len(x)

    def proposals(self, items, uu, vv, exact_sids, reserved, compatible):
        """Reciprocal, one-to-one votes; separately witnessed competitors block a proposal."""
        if self.warped is None or not len(uu): return {}
        self.counts['masks_examined'] += len(items)
        x=np.minimum((uu+self.step//2)//self.step,self.warped.shape[1]-1)
        y=np.minimum((vv+self.step//2)//self.step,self.warped.shape[0]-1)
        ids=self.warped[y,x]
        self.point_prior=ids
        vals,counts=np.unique(ids[ids>0],return_counts=True)
        sizes=dict(zip(vals,counts))
        contenders={}
        for n,i,idx in items:
            if n<6 or n>.35*len(uu):continue
            labels=ids[idx]; vals,counts=np.unique(labels[labels>0],return_counts=True)
            if not len(vals):continue
            j=int(counts.argmax());sid=int(vals[j]);hits=int(counts[j]); other=int(counts.sum())-hits
            if sid in reserved:continue
            # A mask spanning two independently labelled, simultaneously visible
            # surfaces cannot join either on the strength of the pooled appearance.
            if other>=max(3,.13*hits):
                self.counts['mixed_prior_veto']+=1
                continue
            cur=exact_sids[idx]
            if np.count_nonzero((cur>0)&(cur!=sid))>=max(2,.08*n):
                self.counts['current_owner_veto']+=1
                continue
            frac=hits/n; back=hits/int(sizes[sid])
            if hits<5 or frac<.42 or back<.32 or not compatible(sid,i):continue
            accepted=idx[labels==sid]
            if any(np.ptp(a[accepted])+1 < .5*(np.ptp(a[idx])+1) for a in (uu,vv)):continue
            score=2*frac*back/(frac+back)
            contenders.setdefault(sid,[]).append((score,i,accepted))
        out={}
        for sid,entries in contenders.items():
            entries.sort(key=lambda e:(-e[0],e[1]))
            top,i,indices=entries[0]
            if any(top-s<.10 and len(np.intersect1d(indices,ix,assume_unique=True)) < .5*min(len(indices),len(ix))
                   for s,_,ix in entries[1:]):
                self.counts['disjoint_mask_veto']+=1
                continue
            out[i]=sid
        self.counts['mask_proposals']+=len(out)
        return out

    def compact_witnesses(self, masks, uu, vv, measured, dino, quality, possible, *, scoped=False):
        """Certificate for a *new* small entity, not permission to join two.

        A small segment may be only a few 15 cm voxels, yet carry many genuine
        depth samples from several views. Require its own mask, relief against
        the exterior, stable DINO, previous same-SID warp and changed viewpoint.
        No annotation, overlay, semantic class, or peer pose is an input.
        """
        previous,self.tracks=self.tracks,{}
        self.foot_masks={}
        if self.warped is None or not possible or len(uu)!=len(measured):
            return {}
        z,k,T,ns,_,shape=self.current
        x=np.minimum((uu+self.step//2)//self.step,z.shape[1]-1)
        y=np.minimum((vv+self.step//2)//self.step,z.shape[0]-1)
        prior=self.warped[y,x]
        measured=np.asarray(measured)
        kernel=np.ones((3,3),np.uint8)
        claim_masks={};disputed=set()
        for i,m in enumerate(masks):
            if m is None or m.shape!=shape or i>=len(dino) or i>=len(quality) or not np.isfinite(quality[i]) or quality[i]<.5:
                continue
            idx=np.flatnonzero(m[vv,uu])
            if not 8<=len(idx)<=max(8,int(.12*len(uu))):continue
            fresh=measured[idx];ids,ct=np.unique(fresh[fresh>0],return_counts=True)
            if not len(ids):continue
            j=int(ct.argmax()); sid=int(ids[j]);n=int(ct[j])
            if sid not in possible or n<max(8,.63*len(idx)) or ct.sum()-n>max(1,.08*n):continue
            if scoped and n<.94*np.count_nonzero(measured==sid):
                self.counts['footprint_outside_veto']+=1
                continue
            propagated=prior[idx]
            if (np.count_nonzero((propagated==sid)&(fresh==sid))<max(6,.52*n)
                    or np.count_nonzero((propagated>0)&(propagated!=sid))>max(1,.08*n)):continue
            # Only inspect the depth rectangle of a compact, well-owned mask.
            grid=m[::self.step,::self.step]
            gy,gx=np.nonzero(grid)
            if len(gy)<12 or min(np.ptp(gy),np.ptp(gx))<2:continue
            yra=slice(max(0,gy.min()-2),min(z.shape[0],gy.max()+3))
            xra=slice(max(0,gx.min()-2),min(z.shape[1],gx.max()+3))
            roi=grid[yra,xra]; dz=z[yra,xra]; valid=np.isfinite(dz)&(dz>.10)
            if np.count_nonzero(valid&roi)<.75*len(gy):continue
            depth=np.median(dz[valid&roi]); h=np.ptp(gy)*depth/k[1,1];w=np.ptp(gx)*depth/k[0,0]
            if min(h,w)<.025 or max(h,w)>.60:continue
            rim=roi & ~cv2.erode(roi.astype(np.uint8),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            far=cv2.dilate(np.where(~roi & valid,dz,0).astype(np.float32),np.ones((5,5),np.uint8))
            relief=np.count_nonzero(rim&valid&(far>dz+.035))/max(1,np.count_nonzero(rim))
            if relief<.18:continue
            feat=np.asarray(dino[i],dtype=np.float32)
            norm=np.linalg.norm(feat)
            if not np.isfinite(norm) or norm<1e-6:continue
            feat=feat/norm
            rank=(n/len(idx))*min(1.,relief/.5)
            if self.disjoint_birth_veto:
                # Do not reward a SID spanning two separately supported
                # silhouettes. Nested/alternate copies of a mask are not rivals.
                prior_masks=claim_masks.setdefault(sid,[])
                if any(np.intersect1d(idx,r,assume_unique=True).size < .15*min(len(idx),len(r))
                       for r in prior_masks):disputed.add(sid)
                prior_masks.append(idx)
            if sid in self.tracks and rank<=self.tracks[sid][-1]:continue
            p=previous.get(sid); count=1;anchor=T
            if p is not None and p[0].shape==feat.shape and float(p[0]@feat)>=.82:
                count,anchor=p[1]+1,p[2]
            self.tracks[sid]=(feat,count,anchor,rank)
            if scoped:self.foot_masks[sid]=(i,idx[(fresh==sid)&(propagated==sid)])
        for sid in disputed:
            self.tracks.pop(sid,None)
            self.foot_masks.pop(sid,None)
        self.counts['compact_disjoint_veto']+=len(disputed)
        self.counts['compact_witnessed']+=len(self.tracks)
        cert={}
        for sid,(_,n,anchor,_) in self.tracks.items():
            moved=np.linalg.norm(anchor[:3,3]-T[:3,3])>=.035
            turned=np.trace(anchor[:3,:3].T@T[:3,:3])<=1+2*np.cos(np.deg2rad(3))
            if n>=3 and (moved or turned):cert[sid]=n
        self.counts['compact_certified']+=len(cert)
        return cert

    def footprints(self, surfaces, mask_pairs, masks, uu, vv, measured, dino, clips, quality, possible, depth):
        """Experimental finite-lifetime *region* IDs, never a global binding of the coarse SID.

        Split only the current exported observation, not the original voxel/ID
        map. A native row and a footprint cannot claim the same depth sample.
        No earlier or later coarse row is made eligible for this ID.
        """
        cert=self.compact_witnesses(masks,uu,vv,measured,dino,quality,possible,scoped=True)
        self.foot_ids={s:name for s,name in self.foot_ids.items() if s in self.tracks and self.tracks[s][1]>1}
        z,k,*_=self.current
        replaced=set(); extra=[]; projections=[]; output=[]
        for row in surfaces:
            name=str(row['local_id'])
            if row.get('entity_id') is not None or not name.isdecimal() or int(name) not in cert:
                output.append(row);continue
            sid=int(name)
            i,indices=self.foot_masks[sid]
            grid=masks[i][::self.step,::self.step]
            inside=cv2.erode(grid.astype(np.uint8),np.ones((3,3),np.uint8),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
            sampled=np.zeros_like(grid,dtype=np.uint8)
            x=uu[indices]//self.step;y=vv[indices]//self.step
            kept=inside[y,x]
            if np.count_nonzero(kept)<6:
                output.append(row);continue
            x=x[kept];y=y[kept];sampled[y,x]=1
            # Bound a silhouette to near an actual depth sample on this mask.
            dist,nearest=cv2.distanceTransformWithLabels(1-sampled,cv2.DIST_L2,5,labelType=cv2.DIST_LABEL_PIXEL)
            zv=np.zeros(nearest.max()+1,np.float32);zv[nearest[y,x]]=z[y,x]
            visible=inside&(dist<=1.5)&(z>0)&(np.abs(z-zv[nearest])<=.018+.006*z)
            xyz=row['points_camera'];uv=xyz@k.T
            X,Y=np.rint(uv[:,:2]/uv[:,2:]).astype(np.int32).T
            take=np.zeros(len(xyz),bool)
            good=(X>=0)&(Y>=0)&(X<grid.shape[1])&(Y<grid.shape[0])
            take[good]=visible[Y[good],X[good]] & (np.abs(z[Y[good],X[good]]-xyz[good,2])<.018+.006*xyz[good,2])
            if take.sum()<6:
                output.append(row);continue
            if sid not in self.foot_ids:
                self.foot_ids[sid]=self.next_foot_id; self.next_foot_id+=1
            tag=str(self.foot_ids[sid]); eid='mask:warp:'+tag
            # Only original depth sites leave the coarse row; small residual
            # rows without the export minimum (3 measured sites) remain local.
            if np.count_nonzero(~take)>=3:
                output.append(dict(row,points_camera=xyz[~take],support_points=int((~take).sum())))
            replaced.add(name)
            feat=np.asarray(dino[i],np.float32);feat=feat/np.linalg.norm(feat)
            extra.append(dict(local_id='maskseg:warp:'+tag,entity_id=eid,points_camera=xyz[take],dino=feat,
                          clip=clips[i],quality=float(quality[i]),support_points=int(take.sum()),
                          observation_support='current_compact_mask_depth'))
            pix=visible.repeat(self.step,0).repeat(self.step,1)[:depth.shape[0],:depth.shape[1]]
            up=z.repeat(self.step,0).repeat(self.step,1)[:depth.shape[0],:depth.shape[1]]
            projections.append((eid,pix&masks[i]&(depth>0)&(np.abs(depth-up)<=.018+.006*depth)))
        self.counts['footprint_rows']+=len(extra)
        # Native mask-pair votes were computed on the unsplit coarse support.
        # Never pass them on as if they concerned the newly isolated footprint.
        pairs=[p for p in mask_pairs if not any(s in replaced for s in p['local_ids'])]
        return output+extra,pairs,projections

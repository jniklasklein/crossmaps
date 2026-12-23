"""Reversible, source-local part → object hypotheses from measured RGB-D.

An entity raster says *which measured part*, not *which whole object*. This
layer independently tracks compact, depth-connected proposal silhouettes. An
old local ID is used as the display parent; native IDs, points, descriptors,
and cross-rover inputs are never rewritten. An unresolved ID maps to itself.
"""
from dataclasses import dataclass, field
from itertools import combinations
import math

import cv2
import numpy as np

from collab_contrast_witness import _parts, _depth_gap


@dataclass(eq=False)
class _Shape:
    center: np.ndarray
    points: np.ndarray
    span: float
    descriptor: object
    relief: float


@dataclass(eq=False)
class _Region:
    shape: _Shape
    pixels: np.ndarray
    # ID -> (fraction of this silhouette, interior pixel x/y/depth)
    members: dict
    area: int


@dataclass(eq=False)
class _Track:
    anchor: _Shape
    pose: np.ndarray
    last_stamp: int
    # Every entry is a distinct, measured camera view. No accumulated unions.
    views: list = field(default_factory=list)
    references: list = field(default_factory=list)


def _interior(x, y, depth):
    k = np.argmin((x - np.median(x)) ** 2 + (y - np.median(y)) ** 2)
    return int(x[k]), int(y[k]), float(depth[y[k], x[k]])


def _descriptors(surfaces):
    out = {}
    for row in surfaces:
        key = row.get("entity_id")
        val = row.get("capture_dino")
        if val is None:
            val = row.get("dino")
        if key is None or val is None:
            continue
        val = np.asarray(val, dtype=np.float32).ravel()
        if not 0 < val.size <= 8192 or not np.isfinite(val).all():
            continue
        norm = np.linalg.norm(val)
        if norm > 1e-6:
            out[str(key)] = val / norm
    return out


def _extract(owners, local_ids, masks, z, K, pose, step, surfaces, *, allow_blank=False):
    # Native IDs are sometimes sparse; never size an array by an external ID.
    slots, totals = np.unique(owners[owners > 0], return_counts=True)
    total = dict(zip(slots.tolist(), totals.tolist()))
    if not total and not allow_blank:
        return []
    desc = _descriptors(surfaces)
    kernel = np.ones((3, 3), np.uint8)
    back = cv2.dilate(np.where(np.isfinite(z), z, 0), np.ones((5, 5), np.uint8))
    proposals = []
    for index, mask in enumerate(masks):
        if index >= 96:
            break
        if not isinstance(mask, np.ndarray) or mask.dtype != bool or mask.shape != z.shape:
            continue
        for pixels in _parts(mask, z):
            y, x = np.nonzero(pixels)
            if min(np.ptp(x), np.ptp(y)) < 3:
                continue
            if min(x.min(), y.min(), z.shape[1]-1-x.max(), z.shape[0]-1-y.max()) < 1:
                continue  # clipped envelope: its other half could be a neighbor
            rim = pixels & ~cv2.erode(pixels.view(np.uint8), kernel).view(bool)
            relief = float(np.mean(back[rim] > z[rim]+.045))
            if relief < .14:
                continue  # flat paint/tiles are not enclosing silhouettes
            ids = owners[y, x]
            members = {}
            for slot, n in zip(*np.unique(ids[ids > 0], return_counts=True)):
                # Most of this *child's* currently visible pixels must be
                # inside, and a handful of accidental pixels cannot own it.
                if n < max(7, .045*len(y), .78*total[slot]):
                    continue
                if len(local_ids) and slot > len(local_ids):
                    continue
                name = str(local_ids[slot-1]) if len(local_ids) else str(slot)
                inside = ids == slot
                members[name] = (float(n)/len(y), _interior(x[inside], y[inside], z))
            if not (0 if allow_blank else 1) <= len(members) <= 6:
                continue
            sel = np.linspace(0, len(y)-1, min(160, len(y)), dtype=int)
            sy, sx = y[sel], x[sel]
            dz = z[sy, sx]
            cam = np.column_stack(((step*sx-K[0,2])*dz/K[0,0],
                                   (step*sy-K[1,2])*dz/K[1,1], dz))
            pts = np.ascontiguousarray(cam @ pose[:3,:3].T + pose[:3,3], dtype=np.float32)
            span = float(np.linalg.norm(np.diff(np.percentile(pts, [5,95], axis=0), axis=0)))
            if not .045 <= span <= 1.2:
                continue
            features = [(desc[k], p[0]) for k,p in members.items() if k in desc]
            dino = None
            if features and all(v.shape == features[0][0].shape for v,w in features):
                v = sum(v*w for v,w in features)
                dino = v/(np.linalg.norm(v)+1e-12)
            shape = _Shape(np.median(pts,axis=0), pts, span, dino, relief)
            proposals.append(_Region(shape, pixels, members, len(y)))
    # Identical eSAM/auxiliary proposals are one source, not additional votes.
    # Keep genuinely nested parts, but near-duplicates would create false rivals.
    out = []
    for region in sorted(proposals, key=lambda r: (-r.shape.relief, -r.area)):
        if any(min(region.area,q.area) >= .73*max(region.area,q.area)
               and np.count_nonzero(region.pixels & q.pixels) > .81*min(region.area,q.area)
               for q in out):
            continue
        out.append(region)
        if len(out) >= 24:
            break
    return out


def _match(a, b):
    scale = min(a.span,b.span)
    if scale < .56*max(a.span,b.span) or np.linalg.norm(a.center-b.center) > .035+.32*scale:
        return None
    sim = None
    if a.descriptor is not None and b.descriptor is not None and a.descriptor.shape == b.descriptor.shape:
        sim = float(np.clip(a.descriptor @ b.descriptor, -1, 1))
        if sim < .62:
            return None
    radius = np.clip(.025+.06*scale,.03,.065)
    hits = []
    for p,q in ((a.points,b.points),(b.points,a.points)):
        d = cv2.batchDistance(p,q,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0].ravel()
        hits.append(float(np.mean(d < radius**2)))
    mutual,peak = min(hits),max(hits)
    if mutual < .40 or peak < .65:
        return None
    return .70*mutual+.30*peak, mutual, peak, sim


def _different(a,b):
    return (np.linalg.norm(a[:3,3]-b[:3,3]) >= .055
            or a[:3,2] @ b[:3,2] < math.cos(math.radians(4)))


def _depth_recall(tr, rivals, family, slots, owners, z, K, pose, step, descriptors):
    """Revalidate a previously known enclosure against current positive owner rays.

    No proposal or ownership is created here. Multiple first-hand views of
    the same envelope can cover different faces. A confusing alternative or
    a reused native ID that no longer coincides with it makes the view abstain.
    """
    clouds={}
    all_sites={}
    rays={}
    for n in family:
        if n not in slots:
            continue
        y,x = np.nonzero(owners == slots[n])
        if not 7<=len(y)<=z.size*.20:
            return {}
        all_sites[n]=len(y)
        dz=z[y,x]
        valid=np.isfinite(dz)&(dz>.18)&(dz<7.)
        y,x,dz=y[valid],x[valid],dz[valid]
        if len(y)<.78*all_sites[n]:
            return {}
        rays[n]=_interior(x,y,z)
        cam=np.column_stack(((step*x-K[0,2])*dz/K[0,0],(step*y-K[1,2])*dz/K[1,1],dz))
        pts=np.ascontiguousarray(cam@pose[:3,:3].T+pose[:3,3],dtype=np.float32)
        clouds[n]=(pts,y,x)
    if not clouds or any(_depth_gap(ua,ub,z) for ua,ub in combinations(rays.values(),2)):
        return {}
    refs=[tr.anchor,*tr.references]
    for n in clouds:
        d=descriptors.get(n)
        if d is not None:
            comparisons=[float(d @ ref.descriptor) for ref in refs if
                         ref.descriptor is not None and ref.descriptor.shape==d.shape]
            if comparisons and max(comparisons)<.62:
                return {}
    # Each child must explain its own currently claimed pixels: many excellent
    # hits on the large sibling cannot outvote a smaller, different object.
    radius=float(np.clip(.025+.06*tr.anchor.span,.03,.065))
    bank=np.ascontiguousarray(np.concatenate([v.points for v in refs]))
    supported={}
    own=[]
    chosen=[]
    for n,(pts,y,x) in clouds.items():
        dist=cv2.batchDistance(pts,bank,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0].ravel()
        keep=dist<radius**2
        fraction=float(np.count_nonzero(keep))/all_sites[n]
        if fraction<.78:
            return {}
        own.append(fraction)
        pix=np.zeros(owners.shape,bool);pix[y[keep],x[keep]]=True
        supported[n]=pix
        # Bounded density for the reciprocal direction and rival check.
        chosen.append(pts[np.linspace(0,len(pts)-1,min(320,len(pts)),dtype=int)])
    current=np.ascontiguousarray(np.concatenate(chosen))
    def cover(reference):
        ds=cv2.batchDistance(reference.points,current,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0].ravel()
        return float(np.mean(ds<radius**2))
    back=max(cover(v) for v in refs)
    if back<.40:
        return {}
    trust=.70*min(min(own),back)+.30*max(min(own),back)
    for alt in rivals:
        if (min(alt.span,tr.anchor.span)<.56*max(alt.span,tr.anchor.span) or
                np.linalg.norm(alt.center-tr.anchor.center)>.07+.55*tr.anchor.span):
            continue
        ds=cv2.batchDistance(current,alt.points,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0].ravel()
        front=float(np.mean(ds<radius**2))
        if front>=.65:
            other=cover(alt)
            if other>=.40 and .70*min(front,other)+.30*max(front,other)>trust-.07:
                return {}
    return supported


class LocalPartParents:
    """One bounded instance per source/session. An alias is never a union-find edit."""
    def __init__(self, *, confidence=False, max_tracks=64, render_scope="measured"):
        if render_scope not in ("history","measured","depth"):
            raise ValueError("Unknown render scope")
        self.render_scope=render_scope
        self.confidence = confidence
        self.max_tracks = min(128,max(1,int(max_tracks)))
        self.serial = 0
        self.reset_continuity()

    def reset_continuity(self):
        self.tracks = {}
        self.conflicts = {}
        self.aliases = {}
        self.alias_masks = {}
        self._hosts = {}
        self.stamp = self.calibration = None
        self.diagnostics = {}

    def _parents(self):
        eligible = []
        for key,tr in self.tracks.items():
            if len(tr.views) < 2:
                continue
            # Each record contains observed support, *not* an averaged mask.
            counts, major = {}, {}
            for _,members,_ in tr.views:
                for child,fraction in members.items():
                    counts[child] = counts.get(child,0)+1
                    if fraction >= .68:
                        major[child] = major.get(child,0)+1
            if len(counts)>8:
                continue  # location persistently assigned to many competing objects
            pair_edges = set()
            for a,b in combinations(counts,2):
                pair = tuple(sorted((a,b)))
                if pair in self.conflicts:
                    continue
                # A child which owned substantially the whole same silhouette
                # in another view may have changed name at the viewpoint cut.
                # For complementary parts, need two *joint* independent views.
                jointly = sum(a in m and b in m for _,m,_ in tr.views)
                if jointly >= 2 or (a in major and b in major):
                    pair_edges.add(pair)
            if pair_edges:
                eligible.append((key,tr,counts,pair_edges))
        # A child nominated in multiple envelopes is ambiguous. Do not select
        # its most recent parent or allow it to bridge those envelopes.
        occupancy = {}
        for key,tr,counts,edges in eligible:
            for name in {name for e in edges for name in e}:
                occupancy.setdefault(name,set()).add(key)
        result = {}
        self._hosts = {}
        for key,tr,counts,edges in eligible:
            order = sorted((n for n in counts if occupancy.get(n)=={key}),
                           key=lambda n:(next(i for i,(_,m,_) in enumerate(tr.views) if n in m), n))
            done = set()
            for root in order:
                if root in done:
                    continue
                group = [root]
                for child in order:
                    if child==root or child in done:
                        continue
                    # Clique rather than transitive closure: A↔B and B↔C
                    # must not silently erase a measured A/C separation.
                    if all(tuple(sorted((child,n))) in edges for n in group):
                        group.append(child)
                if len(group)>1:
                    done.update(group)
                    result.update((n,root) for n in group if n!=root)
                    self._hosts.update((n,key) for n in group if n!=root)
        return result

    def observe(self, *, stamp, depth, K, pose, owners, local_ids=(), masks=(),
                step=4, calibration=None, surfaces=()):
        stamp = int(stamp)
        self.alias_masks={}
        if self.stamp is not None and stamp <= self.stamp:
            return {}  # old inputs cannot retroactively vote or receive a future ID
        if self.stamp is not None and self.calibration != calibration:
            self.reset_continuity()
        if (not isinstance(depth,np.ndarray) or depth.ndim!=2 or depth.size>2073600
                or not isinstance(owners,np.ndarray) or owners.dtype.kind not in 'iu'
                or not 1<=step<=16 or owners.shape!=depth[::step,::step].shape
                or np.shape(K)!=(3,3) or np.shape(pose)!=(4,4)
                or not np.isfinite(K).all() or not np.isfinite(pose).all()
                or min(K[0,0],K[1,1])<=0):
            return {}
        self.stamp,self.calibration = stamp,calibration
        # Expire the derived graph atomically with its raw witnesses; evicted
        # interpretations can never keep authorizing aliases indefinitely.
        self.tracks = {k:v for k,v in self.tracks.items() if stamp-v.last_stamp<=180e9}
        self.conflicts = {k:v for k,v in self.conflicts.items() if stamp-v<=180e9}
        z = np.ascontiguousarray(depth[::step,::step],dtype=np.float32)
        regs = _extract(owners,local_ids,masks,z,K,pose,step,surfaces)
        # Cannot-link requires a measured *deeper surface* between interior
        # samples. Neither a mere mask boundary nor co-visibility is a veto.
        interiors = {}
        for r in sorted(regs,key=lambda q:q.area):
            for n,(fraction,uv) in r.members.items():
                interiors.setdefault(n,uv)
        for (a,ua),(b,ub) in combinations(interiors.items(),2):
            if _depth_gap(ua,ub,z):
                self.conflicts[tuple(sorted((a,b)))] = stamp
        if len(self.conflicts)>2048:
            self.conflicts=dict(sorted(self.conflicts.items(),key=lambda kv:-kv[1])[:2048])
        keys = list(self.tracks)
        score = np.zeros((len(regs),len(keys)),dtype=float)
        details = {}
        for i,r in enumerate(regs):
            for j,key in enumerate(keys):
                m = _match(r.shape,self.tracks[key].anchor)
                if m is not None:
                    score[i,j]=m[0]
                    details[i,j]=m
        matches = votes = quality_rejected = 0
        recognized = {}
        for i,r in enumerate(regs):
            members = {n:f for n,(f,uv) in r.members.items()}
            if not keys or not score[i].any():
                if len(self.tracks) >= self.max_tracks:
                    continue
                self.serial += 1
                self.tracks[self.serial] = _Track(r.shape,pose.copy(),stamp,[(pose.copy(),members,stamp)])
                continue
            j=int(np.argmax(score[i]))
            rival=max(0.,max(np.delete(score[i],j),default=0.),max(np.delete(score[:,j],i),default=0.))
            if score[i,j]<.55 or score[i,j]-rival<.07:
                continue
            tr=self.tracks[keys[j]]
            tr.last_stamp=stamp
            matches+=1
            recognized[keys[j]] = r
            if len(tr.views)>=12 or not all(_different(pose,p) for p,_,_ in tr.views):
                continue
            _,mutual,peak,sim = details[i,j]
            if self.confidence:
                from collab_parent_confidence import confidence_score
                if min(confidence_score(mutual,peak,r.shape.relief,sim),
                       confidence_score(mutual,peak,tr.anchor.relief,sim)) < .55:
                    quality_rejected+=1
                    continue
            tr.views.append((pose.copy(),members,stamp))
            if self.render_scope=="depth":
                tr.references=(tr.references+[r.shape])[-2:]
            votes+=1
        self.aliases=self._parents()
        # A local child number is not spatially unique. Even after a real
        # historical association it may now label a neighboring object. Only
        # measured owner pixels INSIDE the reobserved envelope may borrow an
        # alias. If other members are visible elsewhere, the frame abstains.
        slots = {str(local_ids[n-1]) if len(local_ids) else str(n):n
                 for n in np.unique(owners[owners>0])
                 if not len(local_ids) or n<=len(local_ids)}
        visible = {}
        for child,root in self.aliases.items():
            if child not in slots:
                continue
            if self.render_scope == "history":   # unsafe historical replay ablation only
                visible[child]=root
                self.alias_masks[child]=owners==slots[child]
                continue
            r=recognized.get(self._hosts[child])
            if r is None or child not in r.members:
                continue
            expected={root,*(n for n,p in self.aliases.items() if p==root)}
            if any(n in slots and n not in r.members for n in expected):
                continue
            visible[child]=root
            self.alias_masks[child]=r.pixels & (owners==slots[child])
        if self.render_scope=="depth":
            # Fall back only to source-local *new depth measurements*, not to
            # a global rewrite. Cache per family so larger groups cost one pass.
            descriptors=_descriptors(surfaces)
            for root in sorted(set(self.aliases.values())):
                children={n for n,p in self.aliases.items() if p==root}
                if not any(n in slots for n in children):
                    continue
                key=self._hosts[min(children)]
                confirmed=_depth_recall(self.tracks[key],
                    (t.anchor for k,t in self.tracks.items() if k!=key),
                    {root,*children},slots,owners,z,K,pose,step,descriptors)
                for n in children & confirmed.keys():
                    visible[n]=root
                    prior=self.alias_masks.get(n)
                    self.alias_masks[n]=confirmed[n] if prior is None else prior | confirmed[n]
        self.diagnostics=dict(regions=len(regs),tracks=len(self.tracks),matched=matches,
                              distinct_view_votes=votes,cannot_links=len(self.conflicts),
                              aliases=len(visible),latent_aliases=len(self.aliases),quality_rejected=quality_rejected)
        return visible

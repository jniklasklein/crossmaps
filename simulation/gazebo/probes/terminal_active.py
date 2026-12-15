"""E8: a second, bounded round of archived RGB-D requests.

No shared frame, intended topology, clock spacing or place IDs. Both ranking
arms consume the same owner summaries and the same already returned fits.
"""
from collections import defaultdict
from functools import lru_cache

import cv2
import numpy as np


RATIO = .5  # Ratio of mean cosine distances; proposal, not a probability.
MIN_BASELINE = .12


def endpoints(pair, visits):
    return tuple(sorted(visits[k] for k in pair))


def unique(score, rival):
    return rival is not None and rival < 1 and (1-score) <= RATIO*(1-rival)


def similarity(features):
    vectors = np.asarray(features, dtype='<f2').astype(np.float32)
    norms = np.linalg.norm(vectors,axis=1)
    if not np.all(np.isfinite(norms) & (norms>0)):
        raise ValueError('Missing descriptor')
    vectors /= norms[:,None]
    return np.clip(vectors @ vectors.T,-1,1)


def paired_score(matrix, a, b):
    """Mean of the two directed average nearest-view cosines."""
    m = matrix[np.ix_(a,b)]
    return float((m.max(axis=0).mean()+m.max(axis=1).mean())/2)


def cache_key(robots, pair):
    return robots[pair[0]], pair[1]


def cold_start(order, robots, visits):
    """Initially fetch only the first target image per receiver and peer area.

    Both owners still process their full local histories. Withholding means
    not fetched for pair fitting, not invisible to the owner's context test.
    """
    first = {}
    return {p:n for p,n in sorted(order.items(),key=lambda z:z[1])
            if first.setdefault((robots[p[0]],visits[p[1]]),p[1])==p[1]}


def material_score(frames, dino):
    """144 B per view. No chromatic evidence => use DINO alone."""
    hist = []
    for frame in frames:
        hsv = cv2.cvtColor(frame['rgb'][::4,::4],cv2.COLOR_BGR2HSV)
        h = cv2.calcHist([hsv],[0,1],(hsv[:,:,1]>48).astype(np.uint8),
                         [18,4],[0,180,0,256]).ravel()
        hist.append(np.sqrt(h/max(h.sum(),1.)))
    x = np.asarray(hist,dtype='<f2').astype(np.float32)
    norm = np.linalg.norm(x,axis=1)
    n = np.outer(norm,norm)
    color = (x @ x.T)/np.maximum(n,1e-8)
    return np.where(n>0,(dino+color.clip(0,1))*.5,dino)


class Directory:
    """Only noisy poses, camera models and FP16 sketches are needed remotely."""
    def __init__(self, frames, visits, descriptors, material):
        self.robots = [f['robot_id'] for f in frames]
        self.visits = visits
        self.ids = [f['id'] for f in frames]
        self.pose = np.stack([f['T_local_camera'] for f in frames])
        self.inverse = np.linalg.inv(self.pose)
        self.dino = descriptors
        self.frames = frames  # Only the requesting owner's depth is projected.
        self.cloud = lru_cache(None)(self._cloud)
        self.coverage = lru_cache(None)(self._coverage)
        self.members = defaultdict(list)
        for k,visit in enumerate(visits):
            self.members[visit].append(k)
        self.scores = [{(a,b):paired_score(matrix,x,y)
                       for a,x in self.members.items() for b,y in self.members.items() if a<b}
                       for matrix in (descriptors,material)]

    def _cloud(self,q):
        f = self.frames[q]
        h,w = f['depth'].shape
        v,u = np.mgrid[8:h:16,8:w:16].reshape(2,-1)
        z = f['depth'][v,u]
        valid = np.isfinite(z) & (z>=.2) & (z<=8)
        return (np.stack([u,v,np.ones_like(u)],1)[valid] @ np.linalg.inv(f['K']).T
                * z[valid,None])

    def _coverage(self,q,t,transform):
        # Prioritize off-centre evidence: a centred repetitive facade alone
        # can fit in the wrong place. Do not look at the requested pixels.
        pred = np.frombuffer(transform,dtype=float).reshape(4,4)
        p = self.cloud(q) @ pred[:3,:3].T + pred[:3,3]
        f = self.frames[t]
        h,w = f['depth'].shape
        proj = p @ f['K'].T
        u,v = (proj[:,:2]/np.maximum(.2,proj[:,2:]) / [w,h]).T
        ok = (p[:,2]>.2)&(p[:,2]<=8)&(u>=0)&(u<1)&(v>=0)&(v<1)
        tiles = np.unique((u[ok]*8).astype(int)+8*(v[ok]*6).astype(int))
        return len(tiles)/48

    def rivals(self,area,present):
        # Even another location on the same rover can reveal a repeated room.
        robots = {self.robots[i] for i in area}
        others = [k for k in present if k not in area and self.robots[k] in robots]
        return tuple((s[area],max((s[tuple(sorted((k,j)))] for k in area for j in others),
                                  default=None)) for s in self.scores)

    def options(self,pair,measured,used,allowed,cold):
        a,b = pair
        h = self.pose[b] @ measured @ self.inverse[a]
        for q in self.members[self.visits[a]]:
            for t in self.members[self.visits[b]]:
                if (q<=t or (q,t) in used or q not in allowed or t not in allowed
                        or q==a or t==b or cache_key(self.robots,(q,t)) in cold):
                    continue
                moves = [np.linalg.norm(self.pose[x,:3,3]-self.pose[y,:3,3])
                         for x,y in ((a,q),(b,t))]
                if min(moves)<MIN_BASELINE:
                    continue
                pred = self.inverse[t] @ h @ self.pose[q]
                overlap = self.coverage(q,t,pred.tobytes())
                novelty = min(min(moves),1.)
                yield (q,t),overlap*(1+novelty),pred

    def choose(self, seeds, order, allowed, cold, other):
        """One request per unresolved link, or abstain. No verifier in this API.

        The passive control maximizes FP16 DINO cosine on exactly the same
        candidates. The active score favors broad overlap, new baselines
        and images that are less easily mistaken for the rival locations.
        """
        menu = []
        for pair, measured in seeds:
            for (q,t),view,pred in self.options(pair,measured,order,allowed,cold):
                rival = self.dino[[q,t]][:,other].max() if other else 1.
                image = float(self.dino[q,t])
                gain = max(0.,image-float(rival))
                active = view*(1+gain/.05)
                tie = self.ids[q],self.ids[t],order[pair]
                menu.append(((-image,tie),(-active,-image,tie),pair,(q,t),pred))
        if not menu:
            return {}
        return {name:min(menu,key=lambda x:x[i])[2:]
                for i,name in enumerate(('passive','active'))}

"""E30: choose from complete, already purchased observations in one direction.

Only change the second paid view if the ordinary image runner-up and its
replacement were fully cached. No new graph traffic, global frame or solver.
"""
from collections import deque
from dataclasses import dataclass

import numpy as np

from collab_landmarks30 import consistency, landmarks


@dataclass
class Capture:
    pose: np.ndarray
    K: np.ndarray
    depth: np.ndarray
    samples: np.ndarray
    objects: object


def describe(frame):
    """Fixed 16 x 12 ray pattern. Keep unknown range distinct from free space."""
    depth, K = frame['depth'], np.asarray(frame['K'])
    h, w = depth.shape
    v, u = np.indices((12,16))
    uv = np.column_stack(((u.ravel()+.5)*w/16, (v.ravel()+.5)*h/12)).astype(int)
    z = depth[uv[:,1], uv[:,0]]
    ok = np.isfinite(z) & (z > .12)
    rays = np.column_stack((uv[ok], np.ones(int(ok.sum())))) @ np.linalg.inv(K).T
    return Capture(np.asarray(frame['T_local_camera']), K, depth,
                   rays*z[ok,None], landmarks(frame))


def _coverage(src, dst, T):
    pts = src.samples @ T[:3,:3].T + T[:3,3]
    z = pts[:,2]
    uv = (pts @ dst.K.T)[:,:2] / np.maximum(.1,z[:,None])
    h, w = dst.depth.shape
    ok = (z > .12) & (uv >= 0).all(1) & (uv[:,0] < w-1) & (uv[:,1] < h-1)
    u,v = np.rint(uv[ok]).astype(int).T
    observed = dst.depth[v,u]
    return np.count_nonzero((observed > .12) &
                            (np.abs(observed-z[ok]) < .12+.035*z[ok])) / 192.


class Placement:
    """Short robust history per receiver/sender. A guess for search, never a proof."""
    def __init__(self):
        self.votes = deque(maxlen=32)

    def add(self, query_id, target_id, query_pose, target_pose, fit):
        if fit is not None and not fit['context']['veto']:
            transform = target_pose @ np.asarray(fit['T']) @ np.linalg.inv(query_pose)
            self.votes.append((query_id, target_id, transform))

    def predict(self, pose):
        if not self.votes:
            return None
        # Compare projections at the query camera, not translations at arbitrary origins.
        transforms = np.stack([t for _,_,t in self.votes])
        current = transforms @ pose
        d = np.linalg.norm(current[:,None,:3,3] - current[None,:,:3,3], axis=2)
        rotations = current[:,:3,:3].reshape(-1,9)
        angle = np.arccos(np.clip(((rotations @ rotations.T)-1)*.5, -1, 1))
        compatible = (d < .30) & (angle < np.deg2rad(12))
        # Count independent observations. A frequently reused photo is one vote.
        support = []
        for mask in compatible:
            pairs = [(q,t) for use,(q,t,_) in zip(mask,self.votes) if use]
            support.append(min(len(set(q for q,_ in pairs)),len(set(t for _,t in pairs))))
        newest = np.arange(len(support))
        winner = max(newest, key=lambda i:(support[i], i))
        if support[winner] == 1 and not compatible[winner].all():
            return None
        if any(s == support[winner] and not compatible[winner,i] for i,s in enumerate(support)):
            return None
        keep = compatible[winner]
        residual = (d + angle)[:,keep].mean(1)
        return transforms[np.argmin(np.where(keep, residual, np.inf))]

def rerank(query, candidates, placement, *, objects):
    """Candidates are (key, global cosine, cached Capture) in image order.

    Reward co-visible depths and similar headings, not proximity of origins.
    Object support is additive: unobserved objects are never negative votes.
    """
    default = candidates[0][0]
    if placement is None or len(candidates) < 2:
        return default
    predicted = placement @ query.pose
    best, choice = -np.inf, default
    for key, cosine, target in candidates:
        T = np.linalg.inv(target.pose) @ predicted
        facing = max(0., T[2,2])
        overlap = .5*(_coverage(query,target,T) + _coverage(target,query,np.linalg.inv(T)))
        # Retain an appearance prior for uncertain poses and weak coverage.
        score = cosine + .22 * overlap + .05 * facing
        if objects:
            score += .22 * consistency(query.objects, target.objects, T)
        if score > best:
            best, choice = score, key
    return choice

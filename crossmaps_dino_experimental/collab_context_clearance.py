"""Conservative replay of context through uncertain local trajectories.

A direct RGB-D fit and a relative pose *propagated* to two nearby views have
different uncertainties. Never project a pixel-sized colour test through an
unverified chain. Only transfer clear-space contradictions that survive a
neighbourhood of possible pixel locations and depth errors.
"""
from functools import lru_cache

import cv2
import numpy as np

from collab_context_history import History as ExactHistory
from collab_scene_context import _distributed, _sample


def clearance(view):
    """Minimum observed range over a ±3 degree square; unknown rays block a veto."""
    k = view['K']
    rx,ry = np.ceil(np.tan(np.deg2rad(3.))*np.diag(k)[:2]).astype(int)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT,(2*rx+1,2*ry+1))
    depth = view['depth']
    masked = np.where(np.isfinite(depth)&(depth>.12)&(depth<=12.),depth,0.).astype(np.float32)
    return cv2.erode(masked,kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0.)


def empty_nodes(nodes, a, b, pose, nearest):
    if not nodes:
        return []
    p = np.concatenate([n.points for n in nodes])
    q = p @ pose[:3,:3].T + pose[:3,3]
    measured, low, high, _ = _sample(a,p)
    valid = measured & (np.maximum(abs(low-p[:,2]),abs(high-p[:,2])) < .05)
    z = q[:,2]
    k = b['K']
    u,v = np.rint(q[:,:2]*[k[0,0],k[1,1]] / np.maximum(z[:,None],.12) +
                  [k[0,2],k[1,2]]).astype(int).T
    h,w = nearest.shape
    valid &= (u>=0)&(u<w)&(v>=0)&(v<h)&(z>.12)
    # Every ray across the uncertainty window must be measured farther away.
    empty = valid & (nearest[v.clip(0,h-1),u.clip(0,w-1)] > z+.25)
    sizes = np.asarray([len(n.points) for n in nodes])
    counts = np.add.reduceat(empty.astype(int),np.cumsum(sizes)-sizes)
    return [nodes[i] for i in np.flatnonzero(counts>=np.maximum(10,.55*sizes))]


class History(ExactHistory):
    def __init__(self,views):
        super().__init__(views)
        self.nearest = lru_cache(16)(lambda k: clearance(self.views[k]))

    def _contradiction(self,i,j,pose):
        reverse = np.linalg.inv(pose)
        a,b = self.views[i],self.views[j]
        left = empty_nodes(self._local(i),a,b,pose,self.nearest(j))
        right = empty_nodes(self._local(j),b,a,reverse,self.nearest(i))
        points = [n.center for n in left]
        points.extend(reverse[:3,:3] @ n.center + reverse[:3,3] for n in right)
        owners = [(k,n.owner) for k,rows in ((i,left),(j,right)) for n in rows]
        return _distributed(points,owners)

"""Directional independence of two cross-agent fits, using measured RGB-D.

For each endpoint, sample points supported by the paired camera's depth.
Ask how many of those points could also be in view at the other local
exposure. A high fraction means that we might be testing the same surfaces
twice. Occlusion, missing depth or colour changes in that second local
exposure do not turn repeated surfaces into positive evidence of novelty.
"""
import numpy as np

from terminal_active_witness import _prepare, _stable


MIN_SUPPORTED = 40


def _project(points, target, transform):
    """Match the E8 witness camera model, image border and usable depth."""
    h,w = target['depth'].shape
    k = target['K']
    p = points @ transform[:3,:3].T + transform[:3,3]
    z = p[:,2]
    u,v = np.rint(p[:,:2]*[k[0,0], k[1,1]]/np.maximum(z[:,None],.2) + k[:2,2]).astype(int).T
    inside = (u>=2) & (v>=2) & (u<w-2) & (v<h-2) & (z>=.2) & (z<=8.)
    return inside,u[inside],v[inside],z[inside]


class Coverage:
    """One cache per immutable frame/fit bank. No reference or archive order."""

    def __init__(self, frames, poses):
        self.frames = frames
        self.poses = poses
        self._points = {}
        self._support = {}
        self._fractions = {}

    def _supported(self, pair, i):
        if (pair,i) not in self._support:
            q,t = pair
            T = self.poses[pair]
            j,T = (t,T) if i==q else (q,np.linalg.inv(T))
            if i not in self._points:
                self._points[i] = _prepare(self.frames[i])[0]
            points = self._points[i]
            target = self.frames[j]
            depth = target['depth']
            inside,u,v,z = _project(points,target,T)
            agree = _stable(depth,u,v) & (np.abs(depth[v,u]-z) <= .06 + .012*z)
            self._support[pair,i] = points[inside][agree]
        return self._support[pair,i]

    def _fraction(self, pair, i, j):
        if (pair,i,j) not in self._fractions:
            points = self._supported(pair,i)
            if len(points)<MIN_SUPPORTED:
                return None
            T = np.linalg.inv(self.frames[j]['T_local_camera']) @ self.frames[i]['T_local_camera']
            mask,_,_,_ = _project(points,self.frames[j],T)
            self._fractions[pair,i,j] = float(mask.mean())
        return self._fractions[pair,i,j]

    def fraction(self, first, second):
        """Four-direction mean in [0,1], or None without independent evidence."""
        a,b = first
        c,d = second
        if len({a,b,c,d})!=4:
            return None
        robots = [self.frames[i]['robot_id'] for i in (a,b,c,d)]
        if robots[0]==robots[1] or set(robots[:2])!=set(robots[2:]):
            return None
        if robots[0]!=robots[2]:
            c,d = d,c
        values = (self._fraction(first,a,c), self._fraction(second,c,a),
                  self._fraction(first,b,d), self._fraction(second,d,b))
        if None in values:
            return None
        return sum(values)/4.

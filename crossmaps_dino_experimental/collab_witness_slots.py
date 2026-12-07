"""Causal alternative for spending an already granted whole-camera keyframe slot.

Not a new identity matcher. Neither a centroid nor a slot priority is evidence of
identity. The caller must commit the selected original capture, at its own pose,
and must not expose the decision before the slot closes.
"""
from collections import Counter, deque
import math

import numpy as np


def compact_sites(frame):
    """Source-frame occupancy hints only; no class names, model call, or peer pose."""
    tf = np.asarray(frame['T_local_camera'])
    sites = {}
    for row in frame.get('surfaces', ())[:256]:
        if row.get('dino') is None or row.get('quality', 0.) < .30:
            continue
        pts = np.asarray(row.get('points_camera', ()))
        if pts.ndim != 2 or pts.shape[1] != 3 or len(pts) < 8:
            continue
        if len(pts) > 96:
            pts = pts[np.linspace(0, len(pts)-1, 96, dtype=int)]
        if not np.isfinite(pts).all() or np.any(pts[:, 2] <= 0):
            continue
        # A native row may contain old fused samples. An admission preference
        # needs current sensor support, not just a projected former object.
        z=frame['depth']; K=frame['K']
        uv=np.rint(pts[:,:2]/pts[:,2:] * [K[0,0],K[1,1]] + [K[0,2],K[1,2]]).astype(int)
        on=((uv>=0)&(uv<z.shape[::-1])).all(axis=1)
        x,y=uv[on].T;pts=pts[on]
        pts=pts[np.abs(z[y,x]-pts[:,2]) < .017+.004*pts[:,2]]
        if len(pts)<8:continue
        low, center, high = np.quantile(pts, [.10, .50, .90], axis=0)
        if not .045 <= np.linalg.norm(high-low) <= .70:
            continue
        xyz = center @ tf[:3, :3].T + tf[:3, 3]
        cell = tuple(np.floor(xyz / .15).astype(int))
        # A family of nested source masks around one point isn't many witnesses.
        sites.setdefault(cell, xyz)
    if not sites:
        return {}
    centers = np.stack(list(sites.values()))
    distance = np.linalg.norm(centers[:, None] - centers, axis=-1)
    nearby = ((distance > .095) & (distance < .45)).any(axis=1)
    return {cell: 1 + int(adjacent) for cell, adjacent in zip(sites, nearby)}


class WitnessSlots:
    """Bounded one-source camera selector. A native slot can never turn into two."""
    def __init__(self):
        self._scope = None
        self._last_stamp = None
        self._recent = deque(maxlen=2)
        self._history = deque(maxlen=8)
        self._first = True

    @staticmethod
    def _near(older, current):
        a = np.linalg.solve(current['T_local_camera'], older['T_local_camera'])
        angle = math.acos(np.clip((a[:3, :3].trace()-1)/2, -1, 1))
        return (0 < current['stamp_ns'] - older['stamp_ns'] <= 700_000_000
                and np.linalg.norm(a[:3, 3]) <= .075 and angle <= math.radians(4))

    def step(self, frame, slot=False, protected=False, allow_replacement=None):
        scope = tuple(frame[k] for k in ('robot_id', 'session_id', 'calibration_id', 'feature_space_id'))
        stamp = frame['stamp_ns']
        if self._scope != scope:
            self._recent.clear()
            self._history.clear()
            self._first = True
            self._last_stamp = None
            self._scope = scope
        if self._last_stamp is not None and stamp <= self._last_stamp:
            raise ValueError('Witness slots need monotonic captures')
        self._last_stamp = stamp
        if not frame.get('integration_allowed', True):
            self._recent.clear()
            self._first = True
            return None
        sites = compact_sites(frame)
        if not slot:
            self._recent.append((frame, sites))
            return None
        # Don't trade an anchor or a calibration boundary for a semantic view.
        options = [(frame, sites)]
        if not (self._first or protected):
            options += [(f, s) for f, s in self._recent if self._near(f, frame)]
        counts = Counter(k for old in self._history for k in old)
        def rank(candidate):
            return sum(value if not counts[k] else value/(1+counts[k])
                       for k, value in candidate[1].items())
        chosen, witnesses = max(options, key=rank)  # tie = original slot
        if chosen is not frame and allow_replacement is not None and not allow_replacement(chosen, frame):
            chosen, witnesses = frame, sites
        self._history.append(tuple(witnesses))
        self._recent.clear()
        self._first = False
        return chosen

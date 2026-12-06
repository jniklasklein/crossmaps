"""Experimental eligibility, not an object-birth or local merge operation.

An unowned segment may supply a *single* view-supported part as a temporary
endpoint. Never attach it to a nearby mature object or to a different raw SID.
These IDs live only in the replay hypothesis and disappear on recomputation.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import combinations
import json

import numpy as np


def _observe(f, s):
    xyz = np.asarray(s['points_camera'], dtype=float)
    v = np.asarray(s.get('dino'), dtype=float)
    if (s.get('quality', 0.) < .3 or xyz.ndim != 2 or xyz.shape[1] != 3 or
            v.ndim != 1 or not len(v) or not np.isfinite(v).all() or np.linalg.norm(v) < 1e-8):
        return None
    xyz = xyz[np.isfinite(xyz).all(1) & (xyz[:,2] > 0)]
    if len(xyz) < 8:
        return None
    xyz = xyz[np.linspace(0, len(xyz)-1, min(96,len(xyz)), dtype=int)]
    pose = np.asarray(f['T_local_camera'])
    cloud = xyz @ pose[:3,:3].T + pose[:3,3]
    # Limit large architecture patches without demanding objects be nonplanar
    # in *each* view: a single cabinet face is a legitimate observed part.
    if np.linalg.norm(np.ptp(np.percentile(cloud,[10,90],axis=0),axis=0)) > 1.30:
        return None
    return (f, cloud, v/np.linalg.norm(v), np.median(cloud,axis=0))


def _overlap(a,b,radius):
    # Symmetric; grazing a larger component with one small tip is insufficient.
    delta = a[:,None,:] - b[None,:,:]
    near = np.einsum('ijk,ijk->ij',delta,delta) < radius**2
    return min(near.any(1).mean(),near.any(0).mean())


def _distinct(a,b):
    fa, fb = a[0], b[0]
    if fa['stamp_ns'] == fb['stamp_ns'] or fa['id'] == fb['id']:
        return False
    ta,tb = fa['T_local_camera'],fb['T_local_camera']
    return (np.linalg.norm(ta[:3,3]-tb[:3,3]) >= .12 or
            (np.trace(ta[:3,:3].T@tb[:3,:3])-1)/2 <= np.cos(np.deg2rad(6)))


def _consistent(a,b):
    return (a[2].shape==b[2].shape and a[2]@b[2] >= .82 and np.linalg.norm(a[3]-b[3]) <= .35
            and _overlap(a[1],b[1],.10) >= .45)


def tracklet_overrides(frames, memberships):
    """Return shadow-only per-observation IDs for a pairwise-consistent track.

    All usable observations in a bounded track must agree, including stationary
    repeats. Require at least two distinct viewpoints. Any previous ownership
    or feature-space break disqualifies it, including low-quality observations.
    Competing, almost coincident co-visible source segments trigger abstention.
    """
    tracks, views, owners = defaultdict(list),defaultdict(list),defaultdict(set)
    spaces, denied = defaultdict(set),set()
    for f in frames:
        source = f['robot_id'], f['session_id']
        for s in f['surfaces']:
            sid = str(s['local_id'])
            track = (*source,sid)
            spaces[track].add(f['feature_space_id'])
            for eid in (s['entity_id'], memberships.get((f['id'],sid))):
                if eid is not None:
                    denied.add(track)
                    owners[source].add(str(eid))
            ob = _observe(f,s)
            if ob is not None:
                tracks[track].append(ob)
                views[f['id']].append((sid,ob))
    out = {}
    for track,obs in tracks.items():
        robot,session,sid = track
        if (track in denied or len(spaces[track])!=1 or not 2<=len(obs)<=16 or
                len({o[0]['id'] for o in obs})!=len(obs)):
            continue
        if not any(_distinct(a,b) for a,b in combinations(obs,2)):
            continue
        if not all(_consistent(a,b) for a,b in combinations(obs,2)):
            continue
        if any(np.linalg.norm(other[3]-ob[3]) < .20 and _overlap(other[1],ob[1],.065) > .45
               for ob in obs for other_sid,other in views[ob[0]['id']] if other_sid != sid):
            continue
        eid = 'part_seed_'+sha256(json.dumps(track).encode()).hexdigest()[:24]
        if eid not in owners[(robot,session)]:
            out.update({(ob[0]['id'],sid):eid for ob in obs})
    return out

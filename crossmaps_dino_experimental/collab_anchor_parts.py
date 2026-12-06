"""Experimental one-stationary-rover part corroboration. No oracle or mutable state.

Call only for a current, reciprocal, unambiguous pair of parent identities in
the same aligned component. This is additional evidence, not a waiver of
candidate, exclusion or one-identity-per-source checks in the caller.
"""
from collections import defaultdict
from itertools import combinations

import numpy as np


# Units are metres, degrees and brightness-normalized thumbnail difference.
# Frozen for comparison before evaluating the Nov 28 maze recordings.
MIN_DINO = .84
MIN_HITS = 9
MIN_COVERAGE = .42
MIN_MEAN_COVERAGE = .58
MAX_RESIDUAL = .035
MIN_PATCH_SPAN = (.09, .045)
MAX_SURFACE_SPAN = (1.00, .72)
PATCH_CENTER_TOLERANCE = .09
MOVING_TRANSLATION = .12
MOVING_THUMBNAIL_CHANGE = .12
ANCHOR_TRANSLATION = .045
ANCHOR_ROTATION_DEG = 3.
MIN_EXPOSURE_GAP_NS = 500_000_000


def _vec(value, size):
    v = np.asarray(value, dtype=float)
    return v if v.shape == (size,) and np.isfinite(v).all() else None


def _credible(w):
    """A little contact at one corner of a long shelf is not an anchor."""
    try:
        dino, residual = float(w['dino']), float(w['residual_m'])
        hits, cov = _vec(w['hits'], 2), _vec(w['coverage'], 2)
        span, center = _vec(w['extent_m'], 2), _vec(w['center_world'], 3)
        whole = np.asarray(w['whole_extent_m'], dtype=float)
        if (hits is None or cov is None or span is None or center is None or
                whole.shape != (2,3) or not np.isfinite(whole).all()):
            return False
        limits = np.sort(whole,axis=1)[:,::-1]
        return (np.isfinite(dino) and dino >= MIN_DINO and 0 <= residual <= MAX_RESIDUAL and
                np.min(hits) >= MIN_HITS and np.min(cov) >= MIN_COVERAGE and np.max(cov) <= 1. and
                np.mean(cov) >= MIN_MEAN_COVERAGE and np.all(np.sort(span)[::-1] >= MIN_PATCH_SPAN)
                and np.min(whole) >= 0 and np.all(limits[:,:2] <= MAX_SURFACE_SPAN))
    except (KeyError,TypeError,ValueError,OverflowError):
        return False


def _view_pair(m, n, stationary):
    """Translation creates independent 3D parallax; pure yaw isn't enough here."""
    if m['robot_id'] != n['robot_id'] or m['session_id'] != n['session_id']:
        return False
    time=lambda f:int(f.get('rgb_stamp_ns') or f['stamp_ns'])
    if abs(time(m)-time(n)) < MIN_EXPOSURE_GAP_NS:
        return False
    a,b=np.asarray(m['T_local_camera']),np.asarray(n['T_local_camera'])
    dist=np.linalg.norm(a[:3,3]-b[:3,3])
    if stationary:
        cos=(np.trace(a[:3,:3].T @ b[:3,:3])-1.)/2
        return bool(dist <= ANCHOR_TRANSLATION and np.clip(cos,-1.,1.) >= np.cos(np.deg2rad(ANCHOR_ROTATION_DEG)))
    if dist < MOVING_TRANSLATION or '_view_thumbnail' not in m or '_view_thumbnail' not in n:
        return False
    x,y=np.asarray(m['_view_thumbnail'],dtype=float),np.asarray(n['_view_thumbnail'],dtype=float)
    return bool(x.size and x.shape==y.shape and np.mean(np.abs(x-y)) >= MOVING_THUMBNAIL_CHANGE)


def anchor_certificate(witnesses, frames_by_id):
    """Return three exact pair IDs witnessing the stable contact, or None.

    Two measured captures at an anchor do *not* count as two viewpoints. To
    corroborate, two translated views on the other rover must each match the
    same anchor capture, and at least one must also match a SECOND exposure
    from that anchor pose. All three must refer to the same two raw segments,
    on the same contour patch in world space, never sibling parts of the same
    mixed parent. Iterate over bounded candidate witnesses supplied by caller.
    """
    tracks=defaultdict(dict)
    for w in witnesses:
        if not _credible(w):
            continue
        ids=tuple(w['frames']); parts=tuple(w['local_ids'])
        if len(ids)!=2 or len(parts)!=2 or not all(fid in frames_by_id for fid in ids):
            continue
        if frames_by_id[ids[0]]['robot_id']==frames_by_id[ids[1]]['robot_id']:
            continue
        tracks[parts][ids]=np.asarray(w['center_world'],dtype=float)
    for parts,edges in sorted(tracks.items()):
        for fixed in (0,1):
            others=defaultdict(list)
            for key in edges:
                others[key[fixed]].append(key)
            for anchor,keys in sorted(others.items()):
                for first,second in combinations(sorted(keys),2):
                    if np.linalg.norm(edges[first]-edges[second]) > PATCH_CENTER_TOLERANCE:
                        continue
                    if not _view_pair(frames_by_id[first[1-fixed]],frames_by_id[second[1-fixed]],False):
                        continue
                    for other, candidates in sorted(others.items()):
                        if other==anchor or not _view_pair(frames_by_id[anchor],frames_by_id[other],True):
                            continue
                        for third in sorted(candidates):
                            if (third[1-fixed] in (first[1-fixed],second[1-fixed]) and
                                max(np.linalg.norm(edges[k]-edges[third]) for k in (first,second))<=PATCH_CENTER_TOLERANCE):
                                return dict(stationary_side=fixed, local_ids=list(parts),
                                            frames=[list(k) for k in (first,second,third)])
    return None


def anchor_ok(witnesses, frames_by_id):
    return anchor_certificate(witnesses, frames_by_id) is not None

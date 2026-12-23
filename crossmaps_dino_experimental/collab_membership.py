"""Reversible late binding of source-local surface observations to a born entity.

Never creates a new entity or changes the identity recorded at capture. The
derived map can forget an assignment if the track later acquires conflicting IDs.
"""
from collections import defaultdict

import numpy as np


def retained_surfaces(surfaces):
    """Keep ordinary source ownership, then one measured floor, then small parts.

    A crowded frame may omit supplemental hypotheses, never native surfaces to
    make space for them. Apply the identical budget to replay and camera overlays.
    """
    native, floor, compact, walls = [], [], [], []
    for row in surfaces:
        eid = str(row.get('entity_id'))
        if eid.startswith('mask:part:'):
            if len(compact)<24: compact.append(row)
        elif eid.startswith('floor:'):
            if not floor: floor.append(row)
        elif eid.startswith('wall:'):
            if len(walls)<5:walls.append(row)
        else:
            native.append(row)
            if len(native)==256: return native
    return (native + floor + compact + walls)[:256]


def evidence_and_current_owners(rows, *, allow_recognition_votes=False):
    """Split 'I see that known local part' from 'new proof these owners coincide'.

    The fresh mask can display an already-established name (including an
    already confirmed shared name) without adding its points to the shared
    identity estimator / candidate competition. Give each channel its own
    original surface caps; render-only rows cannot evict other graph evidence.
    The override is only for a labeled negative-control replay, never live.
    """
    if not isinstance(rows,(list,tuple)):rows=list(rows)
    renderable=retained_surfaces(rows)
    if not allow_recognition_votes and any(s.get('recognition_only') for s in renderable):
        evidential=retained_surfaces(s for s in rows if not s.get('recognition_only'))
    else:
        evidential=renderable
    return evidential,{r.get('entity_id') for r in renderable}


def delayed_memberships(frames):
    tracks = defaultdict(list)
    for frame in frames:
        for surface in frame['surfaces']:
            tracks[(frame['robot_id'], frame['session_id'], surface['local_id'])].append((frame, surface))

    def support(frame, surface):
        pts = np.asarray(surface['points_camera'])
        if len(pts) > 96:
            pts = pts[np.linspace(0, len(pts)-1, 96, dtype=int)]
        tf = frame['T_local_camera']
        return pts @ tf[:3, :3].T + tf[:3, 3]

    inferred = {}
    for rows in tracks.values():
        known = [(f, s) for f, s in rows if s['entity_id'] is not None]
        if len({s['entity_id'] for _, s in known}) != 1:
            continue
        for frame, surface in rows:
            if surface['entity_id'] is not None or surface['quality'] < .3:
                continue
            # Only backfill from a later explicit observation of this exact
            # track. A missing current ID is not permission to carry an old
            # one forward after an object has disappeared or been detached.
            near = [(f,s) for f,s in known if 0 < f['stamp_ns'] - frame['stamp_ns'] <= 20_000_000_000
                    and f['feature_space_id'] == frame['feature_space_id'] and s['quality'] >= .3]
            for f,s in sorted(near, key=lambda pair: pair[0]['stamp_ns'])[:2]:
                a,b = surface.get('dino'), s.get('dino')
                if a is None or b is None or a.shape != b.shape or np.dot(a,b) < .82:
                    continue
                p,q = support(frame, surface), support(f,s)
                if min(len(p), len(q)) < 6:
                    continue
                # Symmetric measured surface overlap, not bbox intersection
                # or room proximity. Partial occlusion can simply abstain.
                close = ((p[:,None,:] - q[None,:,:])**2).sum(axis=2) < .10**2
                if min(close.any(axis=0).mean(), close.any(axis=1).mean()) >= .50:
                    inferred[(frame['id'], str(surface['local_id']))] = s['entity_id']
                    break
    return inferred

"""Read-only camera evidence for an existing scene node. Never an identity vote.

The question is deliberately about a *previously measured patch*, not whether
the whole object still exists. Geometry from another rover or session is not
silently used when registration changes.
"""
from collections import defaultdict
import numpy as np

MAX_POINTS = 96
MAX_PRIORS = 8
MAX_AGE_NS = 20_000_000_000
MIN_RAYS = 6


def _pixel_sites(points, K, shape):
    p = np.asarray(points, dtype=float)
    if p.ndim != 2 or p.shape[1] != 3:
        return np.empty((0,3)), np.empty((0,2), dtype=int)
    p = p[np.isfinite(p).all(axis=1) & (p[:,2] > .1)]
    uvw = p @ K.T
    uv = np.rint(uvw[:,:2] / uvw[:,2:3])
    ok = (uv[:,0] >= 1) & (uv[:,0] < shape[1]-1) & (uv[:,1] >= 1) & (uv[:,1] < shape[0]-1)
    return p[ok], uv[ok].astype(int)


def _frontmost(points, uv, width):
    cell = uv[:,1]*width + uv[:,0]
    sort = np.lexsort((points[:,2],cell))
    return sort[np.r_[True, np.diff(cell[sort]) != 0]] if len(sort) else sort


def _valid_pose(T):
    return (T.shape == (4,4) and np.isfinite(T).all() and np.allclose(T[3],[0,0,0,1])
            and abs(np.linalg.det(T[:3,:3])-1) < .001 and np.allclose(T[:3,:3].T @ T[:3,:3],np.eye(3),atol=.001))


def patch_evidence(old, cur, points):
    if ((old['robot_id'],old['session_id']) != (cur['robot_id'],cur['session_id']) or
        not (0 < cur['stamp_ns'] - old['stamp_ns'] <= MAX_AGE_NS) or
        not old.get('calibration_id') or old['calibration_id'] != cur.get('calibration_id')):
        return None
    A,B = (np.asarray(f.get('T_local_camera'),dtype=float) for f in (old,cur))
    K,K2 = (np.asarray(f.get('K'),dtype=float) for f in (old,cur))
    d,e = (np.asarray(f.get('depth')) for f in (old,cur))
    if (not _valid_pose(A) or not _valid_pose(B) or K.shape != (3,3) or K2.shape != (3,3)
        or not np.isfinite(K).all() or not np.allclose(K,K2) or not np.allclose(K[2],[0,0,1])
        or min(K[0,0],K[1,1]) <= 0 or d.ndim != 2 or d.shape != e.shape or min(d.shape) < 3):
        return None
    T = np.linalg.solve(B,A)
    if np.linalg.norm(T[:3,3]) > .75 or np.trace(T[:3,:3]) < 1+2*np.cos(np.deg2rad(40)):
        return None
    p, uv = _pixel_sites(points,K,d.shape)
    jj = _frontmost(p,uv,d.shape[1]); p,uv=p[jj],uv[jj]
    z=d[uv[:,1],uv[:,0]]
    p=p[np.isfinite(z) & (np.abs(z-p[:,2]) <= .03+.012*p[:,2])]
    if len(p)<MIN_RAYS: return None
    if len(p)>MAX_POINTS: p=p[np.linspace(0,len(p)-1,MAX_POINTS,dtype=int)]
    n=len(p)
    q, px = _pixel_sites(p@T[:3,:3].T+T[:3,3],K,e.shape)
    jj=_frontmost(q,px,e.shape[1]); q,px=q[jj],px[jj]
    counts=dict(nearer=0,consistent=0,farther=0,unknown=0,outside_or_duplicate=n-len(q))
    if len(q):
        x,y=px.T
        # A silhouette edge or hole is not evidence that the object moved.
        vals=np.stack([e[y+dy,x+dx] for dy in (-1,0,1) for dx in (-1,0,1)],axis=1)
        ok=np.all(np.isfinite(vals) & (vals>.1),axis=1)
        dist=vals-q[:,2:3]; tol=(.04+.015*q[:,2:3])
        for key,mask in (('nearer',np.all(dist < -tol,axis=1)),('farther',np.all(dist > tol,axis=1)),
                         ('consistent',np.all(np.abs(dist)<=tol,axis=1))):
            counts[key]=int(np.count_nonzero(ok & mask))
        counts['unknown']=len(q)-sum(counts[k] for k in ('nearer','consistent','farther'))
    state='inconclusive'
    for k in ('nearer','consistent','farther'):
        if counts[k]>=max(MIN_RAYS,.75*n):
            state={'nearer':'nearer_surface','consistent':'compatible_depth','farther':'farther_surface'}[k]
            break
    return dict(state=state, rays=n, **counts)


def attach_view_evidence(graph, frames):
    """Bounded, last-retained-frame inspection; miss/occlusion never merges or removes nodes."""
    by_id={n['id']:n for n in graph['nodes']}
    for node in by_id.values():
        node.pop('view_evidence',None)
    owners={(m['robot_id'],m['session_id'],m['local_id']):n['id'] for n in graph['nodes'] for m in n['members']}
    records={f['id']:f for f in frames}
    sources=defaultdict(list)
    for c in graph['captures']:
        if c['id'] in records: sources[c['robot_id']].append(records[c['id']])
    for robot, fs in sources.items():
        fs.sort(key=lambda f:(f['stamp_ns'],f['id']),reverse=True)
        cur=fs[0]; handled=set()
        for f in fs[:MAX_PRIORS+1]:
            if cur['stamp_ns']-f['stamp_ns']>MAX_AGE_NS: break
            chunks=defaultdict(list)
            for surf in f.get('surfaces',()):
                gid=owners.get((robot,f['session_id'],str(surf.get('entity_id'))))
                if gid is None or gid in handled: continue
                p=np.asarray(surf.get('points_camera',()))
                if p.ndim==2 and p.shape[1]==3:
                    p=p[np.isfinite(p).all(axis=1) & (p[:,2]>0)]
                    if len(p)>=3: chunks[gid].append(p)
            for gid,parts in chunks.items():
                handled.add(gid)  # Only the most recent direct sighting, no search for a convenient result.
                proof=({'state':'measured'} if f is cur else patch_evidence(f,cur,np.concatenate(parts)))
                if proof is not None:
                    by_id[gid].setdefault('view_evidence',[]).append(dict(proof,robot_id=robot,
                        session_id=f['session_id'],reference_capture=f['id'],checked_capture=cur['id']))
    return graph

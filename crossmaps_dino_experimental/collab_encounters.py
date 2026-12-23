"""Reconcile locally measured meetings without assuming rigid *session* odometry.

The incumbent and candidate must be at spatially separate sites on BOTH
sources. A candidate has to predict a second, disjoint, changed camera pair
and align RGB and non-planar depth there. No place labels, shared clock,
ground truth, object IDs, or inferred transforms are graph measurements.
"""
import math
import time
import cv2
import numpy as np

from collab_geometry import pose_delta, verify_rgbd
from collab_provisional import _strong, quality_summary
from collab_rendezvous_registration import _grid, _off_plane, _residual


def _oriented(frames, edge, ref):
    a,b = (frames[edge[k]] for k in ('target_frame','source_frame'))
    m = np.asarray(edge['T_targetcamera_sourcecamera'])
    if b['source_id'] == ref:
        a,b,m = b,a,np.linalg.inv(m)
    if a['source_id'] != ref:
        raise ValueError('No reference endpoint')
    return a,b,m


def _paths(backend, sessions):
    result = {}
    for session in sessions:
        d = theta = 0.
        last = None
        for key in backend.sessions[session]['keyframe_ids']:
            p = backend.keyframes[key]['T_local_camera']
            if last is not None:
                dt,da = pose_delta(last,p)
                d += dt; theta += da
            result[key] = (d,theta)
            last = p
    return result


def _rgbd_agrees(a,b,m):
    """Direct sensor check (never a fit), in both directions on a fixed grid.

    Check supported foreground/texture in multiple portions of BOTH cameras.
    A feature-rich decal on a flat repeating wall does not supply depth relief.
    """
    for s,t,z in ((b,a,m),(a,b,np.linalg.inv(m))):
        g = _grid(s)
        if g is None: return False
        obs = _residual(g,t,z)
        if not _off_plane(g,obs): return False
        valid,dz,loss = obs
        available = valid & (dz >= -.10)
        good = available & (np.abs(dz) <= .075) & (loss <= .30)
        cells = np.bincount(g[2][good],minlength=12)
        occupied = np.flatnonzero(cells >= 6)
        if (len(occupied) < 5 or len(set(occupied//4)) < 2 or len(set(occupied%4)) < 2 or
                good.sum() < max(100, .55*available.sum())):
            return False
    return True


def _separate_bridge(old, new, paths):
    """Physically bounded drift allowance, only across travelled *and* disjoint sites.

    Limits model unvalidated relative translation scale and turn slip, not a
    blanket confidence multiplier on the camera registration itself.
    """
    a,b,m = old; x,y,n = new
    if min(pose_delta(f['T_local_camera'],g['T_local_camera'])[0] for f,g in ((a,x),(b,y))) < 1.5:
        return False
    if (x['stamp_ns']-a['stamp_ns'])*(y['stamp_ns']-b['stamp_ns']) <= 0:
        return False
    length = rotation = 0.
    for f,g in ((a,x),(b,y)):
        d,t = paths[f['id']]; e,u = paths[g['id']]
        if abs(d-e)<2.: return False
        length += abs(d-e); rotation += abs(t-u)
    p = a['T_local_camera']@m@np.linalg.inv(b['T_local_camera'])
    q = x['T_local_camera']@n@np.linalg.inv(y['T_local_camera'])
    delta,angle = pose_delta(p@y['T_local_camera'],q@y['T_local_camera'])
    reverse,_ = pose_delta(np.linalg.inv(p)@x['T_local_camera'],np.linalg.inv(q)@x['T_local_camera'])
    return (max(delta,reverse) <= min(5., .20*length+.15) and
            angle <= min(math.radians(50), math.radians(7)+.15*rotation))


def _measured(e):
    return (not e.get('operator_decision') and e['state']!='rejected' and
            e.get('reason')!='superseded_by_alignment_revision' and
            str(e.get('provenance','')).startswith('rgbd_') and
            e.get('T_targetcamera_sourcecamera') is not None)


def _eligible(backend,e):
    retry=e.get('encounter_strict_retry') or {}
    return (_measured(e) and (_strong(e.get('verification_quality',{}),backend.config) or
            (backend.config.get('encounter_strict_retry') and retry.get('status')=='confirmed' and
             _strong(retry.get('quality',{}),backend.config))))


def _retry_candidate(backend,e):
    if not backend.config.get('encounter_strict_retry') or 'encounter_strict_retry' in e or not _measured(e):
        return False
    # Never fish through rejected registrations. Only an independently
    # verified ORB factor whose sole shortfall is inlier *count* is eligible.
    q=e.get('verification_quality',{})
    target=max(24,backend.config['min_visual_inliers'])
    return ('orb' in str(e.get('matcher','')).lower() and 0<q.get('inliers',0)<target and
            _strong(dict(q,inliers=target),backend.config))


def _retry(backend,e,loops):
    """Run a stricter independent feature check; never change the measured transform.

    At most one extra registration for a retained-capture epoch (including
    idle backfills), two at any local pair of places, and twelve per source
    session pair. Attempts, including failures, are retained on their edges.
    """
    if not _retry_candidate(backend,e): return
    sessions=sorted((e['target_session'],e['source_session']))
    epoch=[backend.sessions[s]['keyframe_ids'][-1] for s in sessions]
    older=[w for w in loops.values() if 'encounter_strict_retry' in w]
    if len(older)>=12 or any(w['encounter_strict_retry']['epoch']==epoch for w in older): return
    frames=backend.keyframes; ref=backend.reference_session
    x,y,_=_oriented(frames,e,ref)
    nearby=0
    for w in older:
        a,b,_=_oriented(frames,w,ref)
        if max(pose_delta(f['T_local_camera'],g['T_local_camera'])[0] for f,g in ((a,x),(b,y)))<=1.5:
            nearby+=1
    if nearby>=2: return
    tic=time.perf_counter()
    s,t=(frames[e[k]] for k in ('source_frame','target_frame'))
    v=verify_rgbd(s,t,min_inliers=max(24,backend.config['min_visual_inliers']),
                  min_overlap=backend.config['min_overlap'],max_rmse=backend.config['max_registration_rmse'])
    q=quality_summary(v)
    rec=e['encounter_strict_retry']=dict(status='insufficient_independent_support',matcher=v.get('matcher'),
        epoch=epoch,elapsed_ms=(time.perf_counter()-tic)*1000,reason=v.get('reason'),quality=q)
    if not v['ok'] or not _strong(q,backend.config) or 'orb' in str(v.get('matcher','')).lower(): return
    d,r=pose_delta(e['T_targetcamera_sourcecamera'],v['T_target_source'])
    rec.update(shift_m=d,angle_deg=math.degrees(r))
    rec['status']='confirmed' if d<=.03 and r<=math.radians(2.) else 'contradictory_transform'


def _exclusions(loops):
    return {frozenset((e['target_frame'],e['source_frame'])) for e in loops.values()
            if e.get('operator_decision') and e['state']=='rejected'}


def _site_cycle(backend, edge, pool, paths, past=()):
    frames=backend.keyframes; ref=backend.reference_session
    x,y,n=_oriented(frames,edge,ref)
    peers=[]
    for e in reversed(list(pool)):
        if e['id']==edge['id'] or not _eligible(backend,e): continue
        a,b,m = _oriented(frames,e,ref)
        if a['id']==x['id'] or b['id']==y['id']: continue
        if a['stamp_ns']==x['stamp_ns'] or b['stamp_ns']==y['stamp_ns']: continue
        if any(abs(paths[f['id']][0]-paths[g['id']][0])>1.5 for f,g in ((a,x),(b,y))): continue
        if not (backend._distinct_views(a,x) or backend._distinct_views(b,y)): continue
        if max(pose_delta(f['T_local_camera'],g['T_local_camera'])[0] for f,g in ((a,x),(b,y)))<.12: continue
        peers.append((e,a,b,m))
        if len(peers)>=32: break
    if not peers or not _rgbd_agrees(x,y,n): return ()
    for e,a,b,m in peers:
        prior = a['T_local_camera']@m@np.linalg.inv(b['T_local_camera'])
        pred = np.linalg.inv(x['T_local_camera'])@prior@y['T_local_camera']
        shift,angle = pose_delta(pred,n)
        if shift>.12 or angle>math.radians(5): continue
        if not all(_separate_bridge(o,(a,b,m),paths) for o in past): continue
        if _rgbd_agrees(a,b,m) and _rgbd_agrees(x,y,pred):
            return (e['id'],edge['id'])
    return ()


def certificate(backend, edge, loops):
    """Return two measured edges or abstain. Never bootstrap from an empty graph."""
    frames=backend.keyframes; ref=backend.reference_session
    sessions=(edge['target_session'],edge['source_session'])
    if (ref not in sessions or set(sessions)!=set(backend.robots.values()) or len(backend.robots)!=2 or
            backend.config['shadow_mode'] or backend._revision_pin(sorted(sessions)) or
            not (_eligible(backend,edge) or _retry_candidate(backend,edge))): return ()
    veto=_exclusions(loops)
    if frozenset((edge['target_frame'],edge['source_frame'])) in veto: return ()
    incumbent=[e for e in loops.values() if e.get('active')]
    if len(incumbent)<2 or any(e.get('operator_decision') for e in incumbent): return ()
    obs=_oriented(frames,edge,ref)
    past=[_oriented(frames,e,ref) for e in incumbent]
    paths=_paths(backend,sessions)
    # Do NOT reinterpret incompatible registrations near an incumbent on even
    # one source. These can be different lookalike locations on the peer.
    if not all(_separate_bridge(o,obs,paths) for o in past): return ()
    if not _eligible(backend,edge):
        _retry(backend,edge,loops)
        if not _eligible(backend,edge): return ()
    pair=_site_cycle(backend,edge,(e for e in loops.values() if not e.get('active') and
                     frozenset((e['target_frame'],e['source_frame'])) not in veto),paths,past)
    if pair and any(_eligible(backend,e) and _rgbd_agrees(*o) for e,o in zip(incumbent,past)): return pair
    return ()


def recovery_certificate(backend, edge, loops, suspension):
    """A later capture can test two local hypotheses after *automatic* withdrawal.

    Only the original frozen measurements can vouch for the old site. Demand
    two disjoint scene-checked camera pairs at BOTH sites and a capture on each
    source strictly newer than the suspension. A delayed job on an old frame,
    a missing incumbent, or an operator decision cannot clear the hold.
    """
    if not suspension or not _eligible(backend,edge) or any(e.get('active') for e in loops.values()): return ()
    frames=backend.keyframes; ref=backend.reference_session
    sessions=(edge['target_session'],edge['source_session'])
    if (ref not in sessions or set(sessions)!=set(backend.robots.values()) or len(backend.robots)!=2 or
            backend.config['shadow_mode'] or backend._revision_pin(sorted(sessions))): return ()
    x,y,n=_oriented(frames,edge,ref)
    if any(f['stamp_ns']<=suspension['watermark'][f['source_id']] for f in (x,y)): return ()
    old=[loops.get(k) for k in suspension['edges']]
    if len(old)<2 or any(not e or e.get('operator_decision') or e['state']=='rejected' for e in old): return ()
    veto=_exclusions(loops)
    if any(frozenset((e['target_frame'],e['source_frame'])) in veto for e in (*old,edge)): return ()
    # These are inert clones only, never re-mark an archived loser as verified.
    candidates=[dict(e,reason=None) for e in old if e.get('reason')=='superseded_by_alignment_revision']
    if len(candidates)!=len(old): return ()
    paths=_paths(backend,sessions)
    past=[_oriented(frames,e,ref) for e in candidates]
    if not all(_separate_bridge(o,(x,y,n),paths) for o in past): return ()
    new_pair=_site_cycle(backend,edge,(e for e in loops.values() if
                         frozenset((e['target_frame'],e['source_frame'])) not in veto),paths,past)
    if not new_pair: return ()
    for e in reversed(candidates):
        if _eligible(backend,e):
            old_pair=_site_cycle(backend,e,candidates,paths)
            if old_pair: return old_pair,new_pair
    return ()


def corrected_seed(backend, loops):
    """Initialize the existing robust graph from corroborated endpoint measurements.

    Interpolate the *camera-position predictions* in the map gauge between
    verified anchors, not translations of transformations at odometry origins.
    No interpolated pose is added as a factor, and no raw observation is edited.
    """
    active = {k:e for k,e in loops.items() if e.get('active') and not e.get('operator_decision')}
    if not any(e.get('encounter_witnesses') and set(e['encounter_witnesses'])<=active.keys() for e in active.values()):
        return {}
    ref = backend.reference_session
    sessions = set(backend.robots.values())
    if len(sessions)!=2 or ref not in sessions or backend._revision_pin(sorted(sessions)): return {}
    peer, = sessions-{ref}
    frames=backend.keyframes; paths=_paths(backend,sessions)
    def arc(f):
        d,t=paths[f['id']]
        return d+.15*t
    knots={}
    for k in sorted(active):
        e=active[k]
        if {e['source_session'],e['target_session']}!=sessions: continue
        a,b,m=_oriented(frames,e,ref)
        knots.setdefault(arc(b),a['T_local_camera']@m@np.linalg.inv(b['T_local_camera']))
    xs=sorted(knots)
    if len(xs)<2: return {}
    out={k:frames[k]['T_local_camera'] for k in backend.sessions[ref]['keyframe_ids']}
    for key in backend.sessions[peer]['keyframe_ids']:
        f=frames[key]; t=arc(f)
        i=np.searchsorted(xs,t)
        l,r=xs[max(i-1,0)],xs[min(i,len(xs)-1)]
        left=knots[l]@f['T_local_camera']
        if l==r: out[key]=left; continue
        right=knots[r]@f['T_local_camera']; u=(t-l)/(r-l)
        p=left.copy()
        p[:3,3]=(1-u)*left[:3,3]+u*right[:3,3]
        log=cv2.Rodrigues(left[:3,:3].T@right[:3,:3])[0]
        p[:3,:3]=left[:3,:3]@cv2.Rodrigues(u*log)[0]
        out[key]=p
    return out

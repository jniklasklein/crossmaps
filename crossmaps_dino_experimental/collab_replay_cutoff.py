"""Bounded estimator-only route-end snapshot for offline experiments.

No RGB-D, scene labels, truth poses, or complete map copies. This is never
loaded by the online estimator. A later parked loop can otherwise alter the
estimated geometry of already captured frames without altering their pixels.
"""
import hashlib
import json
import os
from pathlib import Path
import tempfile


NAME='probe-estimator-cutoff.json'
LIMIT=2*1024**2


def write_cutoff(backend, folder, run, cohort):
    from collab_backend import plain
    if not cohort or len(cohort)>2048 or set(cohort)!=set(backend.keyframes):
        raise ValueError('Cannot freeze an incomplete estimator cohort')
    value=dict(schema=1,run_id=run,kind='terminal_estimator_geometry',revision=backend.revision,
               config=backend.config,robots=backend.robots,reference=backend.reference_session,
               manually_edited=bool(backend.entity_exclusions or any(
                   e.get('operator_decision') for e in backend.entity_links.values())),
               sessions={k:{field:s[field] for field in ('id','robot_id','session_id','keyframe_ids','submap_ids')}
                         for k,s in backend.sessions.items()},
               packets={k:{field:s[field] for field in ('id','source_id','session_id','robot_id','keyframe_ids',
                        'T_local_submap','T_world_submap','aligned')} for k,s in backend.submaps.items()},
               frames={k:[f['source_id'],f['submap_id'],f['stamp_ns'],f['T_submap_camera']]
                       for k,f in backend.keyframes.items()},
               constraints=backend.constraints,candidates=backend.candidates,revision_pairs=backend._revision_pairs)
    if backend.match_events is not None:
        history=backend.match_events.capture_owner_history(cohort)
        if history is not None:value['native_owner_history']=history
        history=backend.match_events.capture_scene_owner_history(cohort)
        if history is not None:value['scene_owner_history']=history
        conflicts=backend.match_events.capture_contests(cohort)
        if conflicts is not None:value['endpoint_contests']=conflicts
    encode=lambda:json.dumps(plain(value),separators=(',',':'),allow_nan=False).encode()
    data=encode()
    if len(data)>LIMIT and 'endpoint_contests' in value:
        del value['endpoint_contests'];data=encode()
    if len(data)>LIMIT and 'scene_owner_history' in value:
        del value['scene_owner_history'];data=encode()
    if len(data)>LIMIT and 'native_owner_history' in value:
        del value['native_owner_history'];data=encode()
    if len(data)>LIMIT:raise ValueError('Estimator cutoff exceeds byte budget')
    with tempfile.NamedTemporaryFile(dir=folder,delete=False) as tmp:
        try:
            tmp.write(data);tmp.flush()
            os.link(tmp.name,Path(folder)/NAME)
        finally:Path(tmp.name).unlink(missing_ok=True)
    return hashlib.sha256(data).hexdigest()


def load_cutoff(folder,run,digest,captures):
    """Use only immutable captured sensor rows from disk, not the current mapping graph."""
    from collab_backend import Backend
    from collab_geometry import valid_transform
    path=Path(folder)/NAME
    if path.is_symlink() or not path.is_file() or path.stat().st_size>LIMIT:
        raise ValueError('Missing or oversized estimator cutoff')
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Estimator cutoff digest mismatch')
    g=json.loads(data)
    if (g['schema']!=1 or g['kind']!='terminal_estimator_geometry' or g['run_id']!=run
            or not 0<len(captures)==len(g['frames'])<=2048 or set(captures)!=set(g['frames'])
            or g['manually_edited'] is not False):
        raise ValueError('Mismatched or manually edited estimator cohort')
    b=Backend(config=g['config'])
    b.revision=g['revision'];b.robots=g['robots'];b.reference_session=g['reference']
    b.sessions=g['sessions'];b.constraints=g['constraints'];b.candidates=g['candidates']
    b._revision_pairs=g['revision_pairs']
    if (b.config['shadow_mode'] or any(e['kind']=='anchor' for e in b.constraints.values())
            or any(e['kind']=='loop' and not {e['source_frame'],e['target_frame']}<=captures.keys()
                   for e in b.constraints.values())):
        raise ValueError('Expected only automatic, pre-cutoff cross-rover evidence')
    for k,(src,sm,stamp,tf) in g['frames'].items():
        f=captures[k]
        if (src,sm,stamp)!=(f['source_id'],f['submap_id'],f['stamp_ns']):raise ValueError('Frame mismatch at estimator cutoff')
        b.keyframes[k]=dict(f,T_submap_camera=valid_transform(tf))
    for k,s in g['packets'].items():
        if not s['keyframe_ids'] or any(b.keyframes[f]['submap_id']!=k for f in s['keyframe_ids']):
            raise ValueError('Packet membership mismatch at estimator cutoff')
        b.submaps[k]=dict(s,T_world_submap=valid_transform(s['T_world_submap']),T_local_submap=valid_transform(s['T_local_submap']))
        b._rebuild_submap(b.submaps[k])
    return b

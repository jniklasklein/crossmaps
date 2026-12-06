"""Did each target really leave the *recorded* camera view and return?

A below-threshold/unknown pixel vote is NOT evidence of absence. Qualify an
away witness only when the entire modeled target is outside the measured
camera frustum at that retained capture's independent Gazebo optical pose.
"""
from itertools import product
import json

import numpy as np


TARGETS = ('tile_atrium/potting_crate','tile_atrium/watering_can',
           'tile_atrium/terracotta_0','tile_atrium/terracotta_1','tile_atrium/terracotta_2')
PHASES = ('tile_atrium','atrium_face_away','atrium_away_baseline','atrium_return')
RETENTION_STATES=('same_id_retained','switched_id','lost_shared','new_shared','shared_neither')


def outside(corners, T_world_optical, K, shape):
    """Conservative: one camera frustum plane must exclude the whole world box."""
    T = np.asarray(T_world_optical, float)
    K = np.asarray(K, float)
    p = (corners - T[:3,3]) @ T[:3,:3]
    h,w = shape
    x,y,z = p.T
    px = K[0,0]*x + K[0,1]*y + K[0,2]*z
    py = K[1,0]*x + K[1,1]*y + K[1,2]*z
    return (max(z) < -.01 or np.max(px+.5*z) < 0 or np.min(px-(w-.5)*z) > 0 or
            np.max(py+.5*z) < 0 or np.min(py-(h-.5)*z) > 0)


def choose_opportunity(target, windows, captures, visibility, proved_outside):
    """No prediction or node ID participates in choosing before/after/gap."""
    inside=lambda f,w: w['start_ns'] <= f['stamp_ns'] < w['end_ns']
    selected=[[f for f in captures if inside(f,w)] for w in windows]
    initial = [f for f in selected[0] if target in visibility[f['id']]]
    returned = [f for f in selected[3] if target in visibility[f['id']]]
    away = [[f for f in captures if proved_outside(f,target) and target not in visibility[f['id']]]
            for captures in selected[1:3]]
    # One retained camera stamp at each different away hold. Do not count
    # duplicates or two copies of a stationary frame from a single hold.
    gaps = [(a,b) for a in away[0] for b in away[1] if
            (b.get('rgb_stamp_ns') or b['stamp_ns'])-(a.get('rgb_stamp_ns') or a['stamp_ns'])>=4_000_000_000]
    if not initial or not returned or not gaps:
        return dict(qualified=False,reason='no_scored_gap',observed_initial=len(initial),observed_return=len(returned),
                    away_witnesses_by_hold=list(map(len,away)))
    before,after = initial[-1],returned[0]
    a,b = gaps[0]
    return dict(qualified=True,before=before['id'],after=after['id'],away=[a['id'],b['id']],
                elapsed_s=(after['stamp_ns']-before['stamp_ns'])/1e9)


def shared_retention(pairs):
    """Four-way intersection: both independently named pre- and post-gap views.

    A shared ID acquired only on the return, or a new ID replacing the old
    one, is not stable cross-rover identity. Missing bilateral opportunity or
    telemetry gives None; a measured observation without an ID is a miss.
    """
    if len(pairs)!=2:return None
    (a,b),(c,d)=pairs
    pre=a&c
    post=b&d
    same=pre&post
    state=('same_id_retained' if same else 'switched_id' if pre and post else
           'lost_shared' if pre else 'new_shared' if post else 'shared_neither')
    return dict(state=state,before_shared_ids=sorted(pre),after_shared_ids=sorted(post),
                surviving_shared_ids=sorted(same))


def run(path, frozen, frames, visibility, samples, repaired_local, repaired_shared, native_steps, scene_steps, node_names):
    from object_truth import ObjectTruth

    scene_info=json.loads((path/'world'/'scene.json').read_bytes())['benchmark']
    if scene_info.get('route_variant') != 'atrium-revisit':
        return None
    route = json.loads((path/'route.json').read_bytes())
    if (route.get('run_id') != path.name or route.get('scenario_id') != scene_info['id']
            or scene_info['id']!='rendezvous_maze_v1' or scene_info.get('furnishings')!='detailed'
            or route.get('status')!='completed'):
        raise ValueError('Revisit requires its own complete detailed-maze route')
    actual=route['windows']
    if ([w['id'] for w in actual]!=[p['id'] for p in scene_info['phases']]
            or [w['id'] for w in actual[-4:]]!=list(PHASES)):
        raise ValueError('Missing or reordered atrium revisit windows')
    windows=actual[-4:]
    last=-1
    for w in windows:
        if (w.get('completed') is not True or type(w.get('start_ns')) is not int or type(w.get('end_ns')) is not int
                or not last <= w['start_ns'] < w['end_ns']):
            raise ValueError('Invalid atrium window timestamps')
        last=w['end_ns']
    world=ObjectTruth.from_sdf(path/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    boxes={}
    for n,name in world.instances.items():
        if name in TARGETS:
            xyz=world.triangles[world.ids==n].reshape(-1,3)
            boxes[name]=np.array(list(product(*zip(xyz.min(axis=0),xyz.max(axis=0)))))
    if set(boxes)!=set(TARGETS):raise ValueError('Atrium revisit fixtures missing')
    def missing(f,target):
        return outside(boxes[target],frozen['frames'][f['id']]['T_world_camera'],f['K'],f['depth'].shape)
    def owners(fid, table, target):
        return {u for u,name in node_names(samples.get(fid,{}),None if table is None else table[fid]).items() if name==target}
    def recorded_tables(history):
        if history is None:return None
        active,tables={},{}
        for fid,changes in history:
            for u,g in changes:
                if g is None:del active[u]
                else:active[u]=g
            tables[fid]={u:active[u] for u in samples.get(fid,{}) if u in active}
        return tables
    tables={'actual_native':recorded_tables(native_steps),'actual_scene_graph':recorded_tables(scene_steps),
            'prefix_scene_replay':repaired_shared if native_steps is not None else None}
    results={};both=0;hits={k:0 if t is not None else None for k,t in tables.items()}
    totals={k:dict.fromkeys(('opportunities','shared_before',*RETENTION_STATES),0) if t is not None else None for k,t in tables.items()}
    for target in TARGETS:
        by_source={}
        visits={k:[] for k in tables}
        for r, vis in sorted(visibility.items()):
            captures=sorted((f for f in frames if f['robot_id']==r),key=lambda f:(f['stamp_ns'],f['id']))
            row=choose_opportunity(target,windows,captures,vis,missing)
            if row['qualified']:
                before,after=row['before'],row['after']
                for method,table in [('raw_local',None),('prefix_repaired_local',repaired_local)]:
                    old,new=(owners(fid,table,target) for fid in (before,after))
                    row[method]=dict(named_before=bool(old),named_after=bool(new),id_retained=bool(old&new))
                for k,t in tables.items():
                    if t is not None:visits[k].append((owners(before,t,target),owners(after,t,target)))
            by_source[r]=row
        eligible=all(v['qualified'] for v in by_source.values())
        retention={k:shared_retention(pair) if eligible else None for k,pair in visits.items()}
        matched={k:bool(v['after_shared_ids']) if v is not None else None for k,v in retention.items()}
        both+=eligible
        for k,res in matched.items():
            if res:hits[k]+=1
        for k,v in retention.items():
            if v is None:continue
            totals[k]['opportunities']+=1
            totals[k]['shared_before']+=bool(v['before_shared_ids'])
            totals[k][v['state']]+=1
        results[target]=dict(by_source=by_source,qualified_both=eligible,same_shared_id_on_return=matched,
                             shared_retention=retention)
    return dict(targets=results,eligible_both=both,shared_on_return=hits,shared_retention=totals,
                status='scored' if both else 'no_bilateral_scored_gap',
                method='Depth-validated named before/return views; two recorded off-frustum captures from separate away holds, >=4s apart. First return and last pre-gap visibility chosen without IDs.')

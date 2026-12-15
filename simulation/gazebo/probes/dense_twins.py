"""E14: archived two-owner drives before leaving the twin rooms.

No dense truth survives in these intervals. A negative verdict depends on a
conservative speed envelope around the recorded exit checkpoint and the total
archived RPE. This can only disprove a transform; never infer a correct pose.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from collab_evaluation import mount
from mv_replay import BASE, ev, score, twin
from mv_verify import adaptive, decide, local

# A conditional sensitivity assumption, NOT a direct measurement or a speed
# used to select frames. Conductor max command .26 m/s, bridge clamp .35 m/s.
SPEED = .50
SKEW_S = .30  # Max between the two Gazebo ticks at checkpoint (poses_now).
E13 = BASE/'object-guided-submaps-20261215'


def envelope(poses, times, checkpoint, slack, rpe, speed=SPEED):
    """Bound each camera's XY distance to a checkpoint's base centre.

    For N RPEs the sum of step translation errors over any k steps is at most
    sqrt(k*N) times RMSE by Cauchy-Schwarz, even with arbitrary yaw drift.
    Chain from *every* retained pose, using the tightest valid distance bound.
    """
    if len(poses) != len(times) or not np.all(np.diff(times)>0) or not (
            np.isfinite(rpe) and rpe>=0 and np.isfinite(slack) and slack>=0 and speed>0):
        raise ValueError('Invalid motion envelope inputs')
    xyz = np.asarray(poses)[:,:3,3]
    steps = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xyz,axis=0),axis=1))]
    n = len(steps)
    hops = np.abs(np.subtract.outer(np.arange(n),np.arange(n)))
    radii = slack + speed*(np.abs(np.asarray(times)-checkpoint)*1e-9+SKEW_S)
    return (np.abs(np.subtract.outer(steps,steps)) + np.sqrt(hops*(n-1))*rpe + radii).min(1)


def negative_reference(frames,exit_window,run,evidence):
    route = json.loads((run/'route.json').read_bytes())
    report = json.loads((evidence/'evaluation.json').read_bytes())
    robots = json.loads((run/'world/scene.json').read_bytes())['robots']
    ref = twin.Reference()
    for row in report['local']:
        r = row['robot_id']
        views = [v for v in frames if v['robot_id']==r]
        if len(views)!=row['samples'] or row['rpe_pairs']!=len(views)-1:
            raise ValueError('Incomplete archived consecutive-camera RPE')
        pose = mount(robots[r]['camera_optical'])
        slack = route['hold_guard_position_m']+route['position_tolerance_m']+np.linalg.norm(pose[:3,3])
        radii = envelope([f['T_local_camera'] for f in views],[f['stamp_ns'] for f in views],
                         exit_window['start_ns'],slack,row['rpe_translation_rmse_m'])
        centre = np.asarray(exit_window['arrival_xy_yaw'][r][:2])
        for f,d in zip(views,radii,strict=True):
            ref[f['id']] = None
            ref.guards[f['id']] = centre,float(d)
    if len(ref)!=len(frames):
        raise ValueError('Missing motion bounds')
    return ref


def cases(runtime=twin.RUNTIME):
    """Yield E13-compatible contacts; keep route and grading data off the wire."""
    runtime = Path(runtime)
    controls = json.loads((E13/'auto.json').read_bytes())
    for name in twin.RUNS:
        run = runtime/name
        evidence = runtime/'archived-recordings'/('benchmark-'+name)/'evidence'
        frames,windows,old = twin._load(run,evidence)
        exit_window, = [w for w in windows if w['id']=='exit_rooms']
        stop = exit_window['start_ns']
        # A fixed moving interval between the initial hold and exit arrival.
        interval = dict(start_ns=stop-35_000_000_000, end_ns=stop-10_000_000_000)
        if interval['start_ns']<=windows[0]['end_ns'] or windows[0]['kind']!='alias_negative':
            raise ValueError('Overlapping route windows')
        views = [f for f in frames if twin._contains(interval,f)]
        key = 'twin_'+name.split('-')[-1]
        cap = controls[key+'_route']['first']['cap']
        ref = negative_reference(frames,exit_window,run,evidence)
        ref.receipt = dict(appearance=old.receipt['appearance'],interval=interval,
                           inputs={f['id']:f['input_sha256'] for f in views},
                           metadata=old.receipt['metadata_sha256'])
        yield key+'_moving',views,cap,ref


def lower_bound(ref,ids,T):
    (a,da),(b,db) = [ref.guards[v] for v in ids]
    return float(max(0.,np.linalg.norm(a-b)-da-db-np.linalg.norm(np.asarray(T)[:3,3])))


def replay(views,cap,ref):
    streams = [[f for f in views if f['robot_id']==r] for r in sorted({v['robot_id'] for v in views})]
    if len(streams)!=2:
        raise ValueError('Need two moving camera streams')
    with ev.worker_settings(len(views)):
        maps,policies = zip(*(adaptive(s) for s in streams))
        if not all(maps):
            raise ValueError('No two-sided measured movement')
        recent = [m if p=='recent' else local(s)
                  for s,m,p in zip(streams,maps,policies,strict=True)]
        decisions = dict(adaptive=decide(*maps,cap),recent=decide(*recent,cap))
    for result in decisions.values():
        score(result,ref)
        for rec in result['records']:
            rec['conditional_error_min_m'] = lower_bound(ref,[side[-1] for side in rec['ids']],rec['T'])
    return dict(policies=list(policies),measurements_m=[
        [float(np.linalg.norm(m.step[:3,3])) for m in ss] for ss in maps],
        speed_envelope_m_s=SPEED, checkpoint_skew_s=SKEW_S,
        receipt=ref.receipt,**decisions)


def run(runtime,out):
    if out.exists():
        raise FileExistsError(out)
    results = {}
    for key,views,cap,ref in cases(runtime):
        row = replay(views,cap,ref)
        results[key] = row
        print(key,len(views),row['policies'],row['measurements_m'],row['adaptive']['picks'],
              [(r['outcome'],r['conditional_error_min_m']) for r in row['adaptive']['records']],flush=True)
    with out.open('x') as stream:
        json.dump(ev.plain(results),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))

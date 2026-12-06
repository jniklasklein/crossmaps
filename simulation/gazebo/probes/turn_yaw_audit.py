"""Read-only forensic yaw decomposition on the *terminal* probe keyframes.

Usage: python probes/turn_yaw_audit.py <sim-run-dir> <recording/evidence>
Stdout is JSON, with an interval for every associated consecutive capture (not
just turns), so a delayed correction while driving straight is not hidden.
"""
import argparse
import json
from pathlib import Path
import re
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_evaluation import heading, mount, rigid, rmse, wrapped
try:
    from .score_separation import load_json, member, plain_file
except ImportError:
    from score_separation import load_json, member, plain_file


def intervals(rows):
    rows=sorted(rows, key=lambda r:r['stamp_ns'])
    pairs=[]
    for a,b in zip(rows, rows[1:]):
        if a['stamp_ns']==b['stamp_ns'] or a['session']!=b['session']:
            raise ValueError('Expected one session with distinct capture stamps per rover')
        actual=wrapped(b['truth']-a['truth'])
        local=wrapped(b['local']-a['local'])
        direction=('left' if actual>0 else 'right') if 15<=abs(actual)<179.999 else 'other'
        p=dict(previous=a['id'],current=b['id'],start_ns=a['stamp_ns'],end_ns=b['stamp_ns'],
               direction=direction,truth_turn_deg=actual,local_error_deg=wrapped(local-actual))
        if a['odom'] is not None and b['odom'] is not None:
            wheel=wrapped(b['odom']-a['odom'])
            correction=wrapped(b['map_odom']-a['map_odom'])
            p.update(wheel_error_deg=wrapped(wheel-actual),map_correction_deg=correction,
                     remaining_local_minus_tf_change_deg=wrapped(local-wheel-correction))
        pairs.append(p)
    summary={}
    for side in ('left','right'):
        vals=[p['local_error_deg'] for p in pairs if p['direction']==side]
        worst=max(vals,key=abs) if vals else None
        total=sum(x*x for x in vals)
        summary[side]=dict(pairs=len(vals),local_rmse_deg=rmse(vals),worst_error_deg=worst,
                           worst_fraction_squared_error=worst*worst/total if total else None)
    return dict(directions=summary,pairs_with_chain=sum('wheel_error_deg' in p for p in pairs),intervals=pairs)


def audit(sim, evidence):
    truth=load_json(sim/'probe-keyframe-truth.json',2*1024**2)
    scene=load_json(sim/'world'/'scene.json',2*1024**2)
    score=load_json(evidence/'evaluation.json',8*1024**2)
    experiment=load_json(sim/'experiment.json',256*1024)
    bench=score['benchmark']
    if (not score['terminal_sample'] or bench['status']!='completed' or
            not sim.name==bench['run_id']==score['run_id']==truth['run_id']==experiment['run_id'] or
            truth['schema']!=1 or not 0<len(truth['frames'])==truth['associated']==score['coverage']['associated']<=512):
        raise ValueError('Expected matching completed experiment and terminal truth capture inventory')
    by={r:[] for r in ('rover_a','rover_b')}
    cameras={r:np.linalg.inv(mount(scene['robots'][r]['camera_optical'])) for r in by}
    cutoff=max(w['end_ns'] for w in bench['windows'])
    for key,v in truth['frames'].items():
        if not re.fullmatch('[a-f0-9]{20}',key):
            raise ValueError('Invalid keyframe ID')
        r=v['robot']
        path=evidence/f'frame-{key}.npz'
        plain_file(path,32*1024**2)
        with zipfile.ZipFile(path) as archive:
            meta=member(archive,'metadata',metadata=True)
            if not 0<archive.getinfo('T_local_camera.npy').file_size<=1024:
                raise ValueError('Oversized saved local transform')
        if (meta['id'],meta['robot_id'],meta['stamp_ns'])!=(key,r,v['stamp_ns']) or meta['stamp_ns']>cutoff:
            raise ValueError('Frame identity/timing mismatch')
        gt=rigid(v['T_world_camera'])
        with np.load(path,allow_pickle=False) as z:
            local=rigid(z['T_local_camera'])
        chain=meta['pose_quality'].get('capture_chain') or {}
        wheel=correction=None
        if chain.get('status')=='available':
            if chain['stamp_ns']!=v['stamp_ns'] or chain['base_frame']!='base_footprint':
                raise ValueError('Capture chain and frame mismatch')
            wheel=heading(rigid(chain['T_odom_base']),np.eye(4))
            correction=heading(rigid(chain['T_map_odom']),np.eye(4))
        by[r].append(dict(id=key, stamp_ns=v['stamp_ns'], session=meta['session_id'],
                          gt=gt,T=local,odom=wheel,map_odom=correction))
    results={}
    for r,rows in by.items():
        if not rows:
            continue
        first=min(rows,key=lambda row:row['stamp_ns'])
        gauge=first['gt']@np.linalg.inv(first['T'])
        for row in rows:
            row.update(truth=heading(row['gt'],cameras[r]),local=heading(gauge@row['T'],cameras[r]))
        results[r]=intervals(rows)
    return dict(run_id=sim.name,units='degrees',rovers=results)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sim',type=Path)
    parser.add_argument('evidence',type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.sim,args.evidence),indent=2,allow_nan=False))

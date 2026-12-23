"""Rebuild a whole-route replay fixture from one completed simulation cohort.

The cutoff, not a phase, object, truth match, or later parked recording, selects
the inputs. This is asynchronous, retained-keyframe footage, not camera-rate
video. RGB, axial depth, intrinsics and estimated local camera pose are copied
unchanged. No old masks, instance IDs, graph poses or matches enter the replay.
The evaluation directory is produced independently after inputs are frozen.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import sys

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
from object_truth import ObjectTruth


ROBOTS = ('rover_a', 'rover_b')


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def write(path, value):
    with path.open('x') as out:
        json.dump(value, out, sort_keys=True, indent=2, allow_nan=False)


def array_file(path, **arrays):
    with path.open('xb') as out:
        np.savez_compressed(out, **arrays)


def gaps(rows):
    times = [r['stamp_ns'] for r in rows]
    if not times or any(a >= b for a, b in zip(times, times[1:])):
        raise ValueError('Missing source or non-increasing source timestamps')
    d = np.diff(times) / 1e9
    return dict(count=len(times), first_stamp_ns=times[0], last_stamp_ns=times[-1],
                min_s=float(d.min()) if d.size else None, median_s=float(np.median(d)) if d.size else None,
                max_s=float(d.max()) if d.size else None,
                intervals_le_1_25_s=int((d <= 1.25).sum()))


def join_cutoff(run, cut, frozen, sha):
    if (cut.get('kind') != 'terminal_estimator_geometry' or cut.get('run_id') != run
            or frozen.get('run_id') != run or frozen.get('estimator_cutoff_sha256') != sha):
        raise ValueError('Unbound run/cutoff/ground-truth receipt')
    frames = cut['frames']
    if not (0 < len(frames) == frozen['associated'] == frozen['retained'] <= 2048
            and frames.keys() == frozen['frames'].keys()):
        raise ValueError('Missing truth or incomplete terminal capture cohort')
    if any(not re.fullmatch(r'[0-9a-f]{20}', key) for key in frames):
        raise ValueError('Invalid frame ID')
    return frames


def export(sim_dir, evidence, out, sensors_only=False):
    sim_dir, evidence, out = (Path(p).resolve() for p in (sim_dir, evidence, out))
    run = sim_dir.name
    route, exp = read(sim_dir/'route.json'), read(sim_dir/'experiment.json')
    if (not re.fullmatch(r'\d{8}-\d{6}-\d+', run)
            or not (route.get('run_id') == exp.get('run_id') == run)
            or not (route.get('scenario_id') == exp.get('scenario') == 'rendezvous_maze_v1')
            or route.get('status') != 'completed'
            or not route.get('windows') or not all(w.get('completed') for w in route['windows'])):
        raise ValueError('Need a complete, explicitly named simulator maze route')
    cutoff_file = sim_dir/'probe-estimator-cutoff.json'
    frozen_file = sim_dir/'probe-keyframe-truth.json'
    cut, frozen = read(cutoff_file), read(frozen_file)
    cutoff_sha = digest(cutoff_file)
    captures = join_cutoff(run, cut, frozen, cutoff_sha)
    scene_path = sim_dir/'world'/'crossmaps_lab.sdf'
    truth = ObjectTruth.from_sdf(scene_path, physical_surfaces=True)
    out.mkdir(exist_ok=False)
    rows = {r: [] for r in ROBOTS}
    mounts, sessions = {}, {}
    for r in ROBOTS:
        (out/r).mkdir()
    for key in sorted(captures):
        file = evidence/f'frame-{key}.npz'
        with np.load(file, allow_pickle=False) as d:
            m = json.loads(str(d['metadata']))
            r, t = m['robot_id'], m['stamp_ns']
            gt = frozen['frames'][key]
            if (r not in rows or m['id'] != key or t != captures[key][2] or gt['stamp_ns'] != t
                    or gt['robot'] != r or captures[key][:2] != [m['source_id'], m['submap_id']]
                    or sessions.setdefault(r, m['session_id']) != m['session_id']):
                raise ValueError('Mixed session, pose, cutoff or source evidence')
            mount = np.linalg.inv(d['T_camera_base'])
            if not np.allclose(mounts.setdefault(r, mount), mount, rtol=0, atol=1e-8):
                raise ValueError('Changing optical mount not supported in this fixture')
            bgr, depth, K, T = (d[k] for k in ('rgb', 'depth', 'K', 'T_local_camera'))
            if (bgr.dtype != np.uint8 or bgr.ndim != 3 or bgr.shape[2] != 3
                    or depth.shape != bgr.shape[:2] or depth.dtype != np.float32
                    or T.shape != (4, 4) or K.shape != (3, 3) or type(t) != int or t <= 0):
                raise ValueError('Malformed persisted RGB-D observation')
            rel = f'{r}/{t}.npz'
            array_file(out/rel, bgr=bgr, depth=depth, K=K, T_local_camera=T, stamp_ns=np.int64(t))
        rows[r].append(dict(stamp_ns=t, path=rel, source_seq=m['seq'], source_frame_id=key,
                            source_payload_sha256=digest(file), sensor_sha256=digest(out/rel)))
    for rr in rows.values():
        rr.sort(key=lambda x:x['stamp_ns'])
    stats = {r:gaps(v) for r,v in rows.items()}
    windows = [{k:w[k] for k in ('id','kind','start_ns','end_ns','completed')} for w in route['windows']]
    manifest = dict(schema=1, mode='whole_maze_retained_keyframes', route_run_id=run,
                    route_profile=exp['route_variant'], route_status='completed', route_windows=windows,
                    route_sha256=digest(sim_dir/'route.json'), experiment_sha256=digest(sim_dir/'experiment.json'),
                    source_cutoff_sha256=cutoff_sha, frozen_truth_sha256=digest(frozen_file),
                    config_sha256=digest(sim_dir/'coordinator-config.json'), source_sessions=sessions,
                    scene=str(scene_path), world_sha256=digest(scene_path),
                    robots=rows, T_base_camera={r:m.tolist() for r,m in mounts.items()},
                    origin_ns=min(s['first_stamp_ns'] for s in stats.values()), source_gaps=stats,
                    local_pose_source=f"persisted source T_local_camera ({exp['local_pose']}); not simulator truth",
                    sampling='all retained captures at terminal cutoff, original asynchronous timestamps; no interpolation or repeats',
                    evaluation=dict(stride=4, instances=truth.instances, pose_source='independent Gazebo at capture'),
                    units=dict(depth='axial metres',stamp_ns='simulation nanoseconds'), color='BGR uint8')
    write(out/'manifest.json',manifest)
    print(f'{out}/manifest.json: {stats}',flush=True)
    if not sensors_only:
        label(out, frozen_file, truth)
    return manifest


def label(out, frozen_file, truth=None):
    out, frozen_file = Path(out), Path(frozen_file)
    m = read(out/'manifest.json')
    scene = Path(m['scene'])
    if digest(frozen_file) != m['frozen_truth_sha256'] or digest(scene) != m['world_sha256']:
        raise ValueError('Changed pose or scene source')
    frozen = read(frozen_file)
    truth = truth or ObjectTruth.from_sdf(scene, physical_surfaces=True)
    if {str(k):v for k,v in truth.instances.items()} != m['evaluation']['instances']:
        raise ValueError('Changed instance ontology')
    dest = out/'evaluation'
    dest.mkdir(exist_ok=False)
    receipts = {}
    for r, rows in m['robots'].items():
        (dest/r).mkdir()
        for row in rows:
            rel, gt = row['path'], frozen['frames'][row['source_frame_id']]
            if digest(out/rel) != row['sensor_sha256']:
                raise ValueError('Changed sensor export')
            pose = np.asarray(gt['T_world_camera'], np.float64)
            with np.load(out/rel, allow_pickle=False) as d:
                ids = truth.label(d['depth'],d['K'],pose,stride=m['evaluation']['stride'])
            array_file(dest/rel, labels=ids.astype(np.int16), T_world_camera=pose)
            receipts[rel] = digest(dest/rel)
    write(dest/'receipt.json',dict(manifest_sha256=digest(out/'manifest.json'), rasters=receipts))
    print(f'{dest}/receipt.json: {len(receipts)} labels',flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sim_dir', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--evidence', type=Path, help='Explicit same-run source evidence directory (including archive)')
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument('--sensors-only', action='store_true', help='Freeze inputs now, render oracle later')
    modes.add_argument('--oracle-only', action='store_true', help='Render scorer-only rasters for a frozen export')
    args = parser.parse_args()
    if args.oracle_only:
        label(args.out,args.sim_dir/'probe-keyframe-truth.json')
    else:
        evidence = args.evidence or (SIM.parents[1]/'crossmaps_dino_experimental'/'.runtime'/'collaboration'/
                                     ('benchmark-'+args.sim_dir.name)/'evidence')
        export(args.sim_dir,evidence,args.out,args.sensors_only)

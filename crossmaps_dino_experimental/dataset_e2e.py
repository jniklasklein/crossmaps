"""Bounded offline CrossMaps evaluation on extracted, registered RGB-D observations.

No bag playback, rover connections, TF lookup or motion commands. Full mode uses
the real PerceptionFleet; geometry mode skips learned semantics explicitly.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
import subprocess
from pathlib import Path
import time

import cv2
import numpy as np

from collab_backend import Backend, plain, validate_config as validated_backend_config
from collab_config import load_config
from collab_geometry import valid_transform
from collab_perception import validate_observation


def write_json(path, value):
    path.write_text(json.dumps(plain(value), indent=2, allow_nan=False) + '\n')


def select_rows(manifest, offset_s, duration_s, max_frames):
    """Select one common acquisition-time window, with no rate-dependent dropping."""
    data = json.loads(manifest.read_text())
    if data.get('schema') != 'crossmaps_rgbd_slice_v1':
        raise ValueError('Expected crossmaps_rgbd_slice_v1 manifest')
    if data.get('pose_source') != 'estimated_odometry':
        raise ValueError('Main benchmark requires estimated_odometry, not ground-truth poses')
    rows = data.get('observations', [])
    if not rows:
        raise ValueError('No observations in manifest')
    previous = {}
    seen = set()
    for row in rows:
        for name in ('robot_id', 'session_id', 'calibration_id'):
            if not isinstance(row.get(name), str) or not row[name]:
                raise ValueError(f'Missing {name}')
        for name in ('seq', 'stamp_ns', 'rgb_stamp_ns'):
            if type(row.get(name)) is not int or row[name] < (0 if name == 'seq' else 1):
                raise ValueError(f'Invalid {name}')
        key = (row['robot_id'], row['session_id'])
        identity = (*key, row['seq'])
        if identity in seen:
            raise ValueError('Duplicate frame identity')
        seen.add(identity)
        old = previous.get(key)
        if old and (row['seq'] <= old['seq'] or row['stamp_ns'] <= old['stamp_ns']):
            raise ValueError('Source observations must have increasing sequence and timestamp')
        previous[key] = row
    start = min(r['stamp_ns'] for r in rows) + round(offset_s*1e9)
    end = start + round(duration_s*1e9)
    selected = sorted((r for r in rows if start <= r['stamp_ns'] < end),
                      key=lambda r: (r['stamp_ns'], r['robot_id'], r['seq']))[:max_frames]
    if not selected:
        raise ValueError('Selected interval has no observations')
    if len({r['robot_id'] for r in selected}) < 2:
        raise ValueError('Collaborative test requires observations from at least two robots')
    return selected


def load_observation(row, directory, max_pixels, slop_s):
    if abs(row['rgb_stamp_ns']-row['stamp_ns'])/1e9 > slop_s:
        raise ValueError('RGB/depth timestamp separation exceeds input sync_slop_s')
    image = cv2.imread(str((directory/row['image']).resolve()), cv2.IMREAD_COLOR)
    if image is None or image.shape[0]*image.shape[1] > max_pixels:
        raise ValueError('Missing or oversized RGB image')
    path = (directory/row['depth']).resolve()
    if path.suffix == '.npy':
        depth = np.load(path, allow_pickle=False)
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if depth is None or depth.ndim != 2 or depth.size > max_pixels:
        raise ValueError('Missing or invalid depth')
    scale = row.get('depth_scale')
    if isinstance(scale, bool) or not isinstance(scale, (int, float)) or not np.isfinite(scale) or scale <= 0:
        raise ValueError('Explicit positive depth_scale is required')
    if row.get('depth_registration') != 'registered':
        raise ValueError('Depth must be registered to rectified RGB; resizing is not registration')
    depth = depth.astype(np.float32)*scale
    depth[~np.isfinite(depth) | (depth <= 0)] = 0
    if np.count_nonzero(depth) < 80:
        raise ValueError('Insufficient valid depth')
    packet = {k: row[k] for k in ('robot_id', 'session_id', 'calibration_id', 'seq', 'stamp_ns', 'rgb_stamp_ns')}
    packet.update(rgb=image, depth=depth, K=np.asarray(row['K'], dtype=float),
                  T_local_camera=valid_transform(row['T_local_camera']),
                  depth_registration='registered_dataset', pose_quality='estimated_odometry_not_validated',
                  received_monotonic=time.monotonic())
    validate_observation(packet)
    return packet


class MobileClipRetrieval:
    """Add one global descriptor while preserving the geometry arm's pose and pixels."""
    def __init__(self):
        import open_clip
        import torch
        self.torch = torch
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            'MobileCLIP-S1', pretrained='datacompdr')
        self.model.eval()

    def process(self, packet):
        from PIL import Image
        rgb = Image.fromarray(cv2.cvtColor(packet['rgb'], cv2.COLOR_BGR2RGB))
        with self.torch.inference_mode():
            descriptor = self.model.encode_image(self.preprocess(rgb).unsqueeze(0))
        return dict(packet, global_descriptor=descriptor[0].float().cpu().numpy(),
                    feature_space_id='MobileCLIP-S1/datacompdr')


def full_bag_keyframes(rows, budget):
    """Allocate slots per source; sample the ordered track including both endpoints."""
    sources = {}
    for i, row in enumerate(rows):
        sources.setdefault((row['robot_id'], row['session_id']), []).append(i)
    if budget < 2 * len(sources):
        raise ValueError('Keyframe budget must cover both endpoints of every source')
    quotas = {key: 0 for key in sources}
    while sum(quotas.values()) < min(budget, len(rows)):
        for key in sorted(sources):
            if quotas[key] < len(sources[key]) and sum(quotas.values()) < budget:
                quotas[key] += 1
    return {indices[i] for key, indices in sources.items()
            for i in np.linspace(0, len(indices)-1, quotas[key]).round().astype(int)}


def evaluate(rows, loader, config, output, fleet=None, mode='geometry', publish=None, scheduled=None):
    """Injectable perception seam permits orchestration tests without model weights."""
    output.mkdir(parents=True, exist_ok=False)
    backend = Backend(config['backend'], output/'evidence')
    write_json(output/'config.json', dict(config, backend=backend.config))
    durations, counts, rejected = [], Counter(), 0
    from scipy.spatial.transform import Rotation
    connected = set()
    joins = []
    active_edges = set()
    started = time.perf_counter()
    logged = set()
    next_snapshot = 0.0
    latest = {}
    with (output/'timings.jsonl').open('w') as stream, (output/'candidates.jsonl').open('w') as proposals:
        for index, row in enumerate(rows):
            if scheduled is not None and index not in scheduled:
                counts[row['robot_id']] += 1
                stream.write(json.dumps(dict(robot=row['robot_id'],seq=row['seq'],stamp_ns=row['stamp_ns'],
                                             keyframe_scheduled=False))+'\n')
                continue
            mark = time.perf_counter()
            packet = loader(row)
            loaded = time.perf_counter()
            packet['received_monotonic'] = row['stamp_ns'] / 1e9
            if fleet is not None:
                enriched = fleet.process(packet)
            else:
                # Geometry-only baseline is NOT the complete learned semantic pipeline.
                enriched = dict(packet, feature_space_id='geometry_only_v1')
            perceived = time.perf_counter()
            backend.ingest(enriched)
            if publish:
                latest[row['robot_id']] = row
                processed = sum(counts.values()) + 1
                if time.monotonic() >= next_snapshot or processed == len(rows):
                    publish(backend.snapshot(), latest, processed, len(rows))
                    next_snapshot = time.monotonic() + 1
            for candidate in backend.candidates.values():
                if candidate['id'] not in logged:
                    proposals.write(json.dumps(plain(candidate), allow_nan=False) + '\n')
                    logged.add(candidate['id'])
            aligned = {m['robot_id'] for m in backend.submaps.values() if m['aligned']}
            active = {e['id'] for e in backend.constraints.values() if e['active'] and e['kind'] == 'loop'}
            for robot in sorted(aligned - connected):
                joins.append(dict(robot_id=robot, stamp_ns=row['stamp_ns'],
                                  newly_active_edges=sorted(active - active_edges)))
            connected, active_edges = aligned, active
            finished = time.perf_counter()
            rejected += not enriched.get('integration_allowed', True)
            counts[packet['robot_id']] += 1
            timing = dict(keyframe_scheduled=True,robot=packet['robot_id'], seq=packet['seq'], stamp_ns=packet['stamp_ns'],
                          input_s=loaded-mark, perception_s=perceived-loaded,
                          backend_s=finished-perceived, total_s=finished-mark,
                          stages_ms=enriched.get('timings_ms', {}))
            durations.append(timing['total_s'])
            stream.write(json.dumps(timing, allow_nan=False)+'\n'); stream.flush()
    backend.command({'action': 'save'})
    snapshot = backend.snapshot()
    write_json(output/'snapshot.json', snapshot)
    trajectories = []
    for frame in backend.keyframes.values():
        submap = backend.submaps[frame['submap_id']]
        trajectories.append(dict(robot_id=frame['robot_id'], session_id=frame['session_id'],
                                 key=frame['id'], stamp_ns=frame['stamp_ns'], aligned=submap['aligned'],
                                 T_local_camera=frame['T_local_camera'],
                                 T_world_camera=(submap['T_world_submap'] @ frame['T_submap_camera'])
                                 if submap['aligned'] else None))
    write_json(output/'trajectories.json', trajectories)
    write_json(output/'connections.json', joins)
    for robot in counts:
        for frame_name, field in [('local', 'T_local_camera'), ('world', 'T_world_camera')]:
            with (output/f'{robot}-{frame_name}.tum').open('w') as stream:
                for frame in trajectories:
                    if frame['robot_id'] != robot or frame[field] is None:
                        continue
                    pose = frame[field]
                    seconds, nanos = divmod(frame['stamp_ns'], 10**9)
                    quat = Rotation.from_matrix(pose[:3, :3]).as_quat()
                    print(f'{seconds}.{nanos:09d}', *pose[:3, 3], *quat, file=stream)
    elapsed = time.perf_counter()-started
    summary = dict(mode=mode, processed=dict(counts), pose_rejections=rejected,
                   retained_keyframes=len(backend.keyframes), graph=snapshot['stats']['graph'],
                   accepted_loops=snapshot['stats']['accepted_loops'],
                   aligned_robots=[r['robot_id'] for r in snapshot['robots'] if r['aligned']],
                   capacity_reason=backend.capacity_reason, elapsed_s=elapsed,
                   observations_per_second=len(rows)/elapsed,
                   median_observation_s=float(np.median(durations)),
                   p95_observation_s=float(np.percentile(durations, 95)),
                   accuracy_evaluated=False, shadow_mode=config['backend'].get('shadow_mode', True),
                   notes='Offline wall time (includes first-use loading); not sensor-to-map latency. '
                         'No GT alignment, ATE, peak memory, or real-time performance claim.')
    write_json(output/'summary.json', summary)
    return summary


def synthetic_slice(output):
    from collab_demo import observations
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for step in range(6):
        for packet in observations(step):
            key = f'{packet["robot_id"]}-{step}'
            cv2.imwrite(str(output/f'{key}.png'), packet['rgb'])
            np.save(output/f'{key}.npy', packet['depth'])
            rows.append(dict(robot_id=packet['robot_id'], session_id='synthetic', seq=step,
                             stamp_ns=1_000_000_000+step*1_000_000_000,
                             rgb_stamp_ns=1_000_000_000+step*1_000_000_000,
                             calibration_id=packet['calibration_id'], image=f'{key}.png',
                             depth=f'{key}.npy', depth_scale=1., depth_registration='registered',
                             K=packet['K'].tolist(), T_local_camera=packet['T_local_camera'].tolist()))
    path = output/'manifest.json'
    write_json(path, dict(schema='crossmaps_rgbd_slice_v1', pose_source='estimated_odometry',
                          synthetic=True, description='Ideal synthetic poses; plumbing test, NOT an odometry benchmark.',
                          observations=rows))
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path)
    parser.add_argument('--synthetic', action='store_true', help='Generate fixture; not real dataset/model validation')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--config', type=Path)
    parser.add_argument('--mode', choices=['geometry', 'semantic', 'full'], default='full')
    parser.add_argument('--offset-s', type=float, default=0.)
    parser.add_argument('--duration-s', type=float, default=30.)
    parser.add_argument('--max-frames', type=int, default=40)
    parser.add_argument('--allow-auto-alignment', action='store_true', help='Existing corroboration policy; never GT/manual alignment')
    parser.add_argument('--full-bag',action='store_true')
    parser.add_argument('--dashboard-state', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    args = parser.parse_args(argv)
    if bool(args.manifest) == args.synthetic:
        parser.error('Choose exactly one of --manifest or --synthetic')
    if not np.isfinite(args.offset_s) or args.offset_s < 0 or not np.isfinite(args.duration_s) or args.duration_s <= 0 or args.max_frames < 1:
        parser.error('Invalid interval/frame limit')
    output = args.output.resolve()
    if output.exists():
        parser.error('Output must be a new directory')
    if args.synthetic and args.mode != 'geometry':
        parser.error('Synthetic fixture is geometry-only; use real data for full mode')
    manifest = (synthetic_slice(output.with_name(output.name+'-input')) if args.synthetic else args.manifest.resolve())
    config = load_config(args.config)
    config['backend']['shadow_mode'] = not args.allow_auto_alignment
    rows = select_rows(manifest, args.offset_s, args.duration_s, args.max_frames)
    if args.full_bag and len(rows) != len(json.loads(manifest.read_text())['observations']):
        parser.error('Full-bag evaluation requires every prepared observation')
    scheduled = None
    if args.full_bag:
        scheduled = full_bag_keyframes(rows, validated_backend_config(config['backend'])['max_keyframes'])
        config['backend']['keyframe_seconds'] = 0
    known = {r['id']: r for r in config['robots']}
    if any(row['robot_id'] not in known for row in rows):
        parser.error('Manifest robot IDs must occur in --config robots')
    def loader(row):
        return load_observation(row, manifest.parent, config['input']['max_pixels'], config['input']['sync_slop_s'])
    # Fail on bad files/calibration before creating a run or loading models.
    for row in rows:
        loader(row)
    if args.validate_only:
        print(json.dumps({'valid': True, 'selected_frames': len(rows), 'robots': sorted({r['robot_id'] for r in rows})}))
        return
    fleet = context = None
    try:
        if args.mode == 'semantic':
            fleet = MobileClipRetrieval()
        if args.mode == 'full':
            os.environ['ROS_LOCALHOST_ONLY'] = '1'
            os.environ['ROS_DOMAIN_ID'] = '89'
            import rclpy
            from collab_perception import PerceptionFleet
            context = rclpy.context.Context()
            rclpy.init(args=[], context=context, domain_id=89)
            fleet = PerceptionFleet(config, context=context)
        def publish(snapshot, latest, processed, total):
            snapshot.update(mode='recorded_replay', replay_label=f"{rows[0]['session_id']} · {args.mode} · {processed}/{total} observations")
            images = {robot: str(manifest.parent / row['image']) for robot, row in latest.items()}
            tmp = args.dashboard_state.with_suffix('.tmp')
            tmp.write_text(json.dumps(dict(snapshot=snapshot, images=images), allow_nan=False))
            tmp.replace(args.dashboard_state)
        summary = evaluate(rows, loader, config, output, fleet, args.mode,
                           publish if args.dashboard_state else None, scheduled)
        write_json(output/'provenance.json', dict(manifest=str(manifest),
                   code_revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=Path(__file__).parent,text=True).strip(),
                   keyframe_policy='evenly_spaced_per_source_v1' if scheduled is not None else 'backend_motion',
                   evaluation_scope='full_bag' if args.full_bag else 'slice',
                   manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                   synthetic=bool(json.loads(manifest.read_text()).get('synthetic', False)),
                   selected=[{k:r[k] for k in ('robot_id', 'session_id', 'seq', 'stamp_ns')} for r in rows]))
        print(json.dumps(summary, indent=2))
        if summary['capacity_reason']:
            raise SystemExit('Run reached capacity; this is not a complete slice evaluation')
    finally:
        if args.mode == 'full' and fleet is not None:
            fleet.close()
        if context is not None:
            context.try_shutdown()


if __name__ == '__main__':
    main()
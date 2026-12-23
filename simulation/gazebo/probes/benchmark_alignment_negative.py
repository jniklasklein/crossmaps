"""E2 hard negative only: cold replay of the archived separate-room hold.

No dense truth survives for this seed. Use route bounds to certify failures,
not inferred per-frame poses. This cannot measure time to correct alignment.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from alignment_pairs import APP, MATCHER, SCORING, all_pairs, geometry, read, sha, worker_settings
from benchmark_alignment import Trial
from collab_alignment_policy import RESEARCH_MODES, history
from collab_discriminating_views import _recent, _rivals
from collab_material_evidence import contradiction
from collab_provisional import derive_previews


def load_hold(run, evidence):
    experiment, route = read(run/'experiment.json'), read(run/'route.json')
    ref, state = read(evidence/'evaluation.json'), read(evidence/'state.json')
    benchmark = ref['benchmark']
    if (any(r['run_id'] != run.name for r in (experiment, route, ref, benchmark))
            or experiment['scenario'] != 'twin_rooms_v1' or experiment['sensor_profile'] != 'clean'
            or experiment['protocol_hash'] != benchmark['experiment']['protocol_hash']
            or not ref.get('terminal_sample') or not benchmark['protocol_clean']
            or not benchmark['complete_telemetry'] or benchmark['status'] != 'completed'
            or route['status'] != 'completed' or ref['coverage']['missing']
            or any(e.get('operator_decision') for e in state['constraints'].values())):
        raise ValueError('Require a complete, untouched clean twin trial')
    hold, = [w for w in route['windows'] if w['kind'] == 'alias_negative']
    label, = [w for w in benchmark['windows'] if w['kind'] == 'alias_negative']
    if (not hold['completed'] or label['status'] != 'closed'
            or any(hold[k] != label[k] for k in ('id', 'start_ns', 'end_ns'))):
        raise ValueError('Hold labels disagree')
    ids = {k for s in state['sessions'].values() for k in s['keyframe_ids']}
    if len(ids) != ref['coverage']['keyframes']:
        raise ValueError('Recording changed after evaluation')
    frames, hashes = [], {}
    for path in evidence.glob('frame-*.npz'):
        with np.load(path, allow_pickle=False) as data:
            f = json.loads(data['metadata'].item())
            if path.name != f"frame-{f['id']}.npz" or f['id'] not in ids:
                raise ValueError('Unbound input')
            ids.remove(f['id'])
            if not all(hold['start_ns'] <= f[k] <= hold['end_ns'] for k in ('stamp_ns','rgb_stamp_ns')):
                continue
            for name in ('rgb','depth','K','T_local_camera','T_camera_base','points_camera',
                         'colors','global_descriptor','geometry_descriptor'):
                f[name] = data[name] if data[name].size else None
            for i, surface in enumerate(f['surfaces']):
                for field in ('dino','clip','points_camera','capture_dino'):
                    name = f's{i}_{field}'
                    surface[field] = data[name] if name in data and data[name].size else None
            frames.append(f)
            hashes[f['id']] = sha(path)
    if (ids or Counter(f['robot_id'] for f in frames) != label['retained_captures']
            or len({f['source_id'] for f in frames}) != 2 or len({f['feature_space_id'] for f in frames}) != 1):
        raise ValueError('Incomplete or incompatible evidence')
    frames.sort(key=lambda f:(f['received_monotonic'], f['robot_id'], f['id']))
    for f in frames:
        f['arrival_s'] = f['received_monotonic'] - frames[0]['received_monotonic']
    return frames, hashes, state['config'], route, hold, experiment


def lower_bound(query, target, route, hold, transform):
    # Triangle inequality: subtract BOTH mount offsets, measured arrival
    # tolerances and subsequent hold drift, then the estimated camera spacing.
    frames = (query, target)
    xy = [hold['arrival_xy_yaw'][f['robot_id']][:2] for f in frames]
    guard = 2 * (route['hold_guard_position_m'] + route['position_tolerance_m'])
    mounts = sum(np.linalg.norm(f['T_camera_base'][:3,3]) for f in frames)
    return max(0., float(np.linalg.norm(np.subtract(*xy)) - guard - mounts - np.linalg.norm(transform[:3,3])))


def arm(frames, cfg, mode, grid, veto):
    trial = Trial(cfg, mode, grid)
    # Trial normally pins this gate off. Re-enable just the native check for
    # a paired diagnostic, never changing the underlying RGB-D measurements.
    trial.config['material_contradiction_veto'] = veto
    opportunities, rivals, active, preview, kept = 0, 0, set(), 0, set()
    for f in frames:
        # Audit opportunities before ingest, without exposing this count to the estimator.
        peers = [t for t in trial.keyframes.values() if t['robot_id'] != f['robot_id']]
        if len(peers) >= 2:
            opportunities += 1
            prior = list(history(trial, f['source_id'], peers[0]['source_id']))
            poses = _recent(f, peers[0], prior)
            rivals += int(bool(poses) and _rivals(f['T_local_camera'], poses) is not None)
        step = trial.step(f)
        for e in trial.constraints.values():
            if e['kind'] == 'loop':
                pair = e['source_frame'],e['target_frame']
                kept.add(pair if pair in grid else pair[::-1])
        active.update(step['active'])
        preview += int(bool(derive_previews(trial)[1]))
    return list(trial.checks), active, opportunities, rivals, preview, kept


def run(run, evidence):
    frames, hashes, cfg, route, hold, exp = load_hold(run, evidence)
    recipe = dict(min_inliers=cfg['min_visual_inliers'], min_overlap=cfg['min_overlap'],
                  max_rmse=cfg['max_registration_rmse'], matcher_mode='auto')
    if cfg['shadow_mode'] or cfg['verifications_per_keyframe'] != 2:
        raise ValueError('Expected automatic acceptance with two checks')
    with worker_settings(len(frames)):
        grid = {(q['id'],t['id']):geometry.verify_rgbd(q,t,**recipe) for q,t in all_pairs(frames)}
    trials = {(mode,veto):arm(frames,cfg,mode,grid,veto)
              for mode in ('multicue', *RESEARCH_MODES) for veto in (False, True)}
    # Grade only after all arms have finished. Uncertified != correct.
    by_id = {f['id']:f for f in frames}
    bounds = {(q,t):lower_bound(by_id[q],by_id[t],route,hold,v['T_target_source'])
              for (q,t),v in grid.items() if v['ok']}
    wrong = {k for k,d in bounds.items() if d > SCORING['max_translation_m']}
    vetoed = {(q,t) for q,t in bounds
              if contradiction(by_id[t],by_id[q],grid[q,t]['T_target_source'])}
    arms, material = {}, {}
    for (mode,veto),(checks,active,opportunities,rivals,preview,kept) in trials.items():
        raw = bounds.keys() & set(checks)
        if kept != (raw - vetoed if veto else raw):
            raise ValueError('Native gate and offline material audit disagree')
        summary = dict(checked=len(checks), rgbd_verified=len(raw), vetoed=len(raw-kept),
                       verified=len(kept), false_verified=len(wrong & kept), ever_confirmed=len(active),
                       false_ever_confirmed=len(wrong & active), steps_with_preview=preview,
                       queries_with_two_peer_frames=opportunities, queries_with_two_peer_frames_and_rivals=rivals,
                       checks_changed_vs_hybrid=checks != trials['hybrid',veto][0],
                       checks_changed_vs_no_veto=checks != trials[mode,False][0])
        (material if veto else arms)[mode] = summary
    return dict(schema=1, scope='Cold disjoint hold only; correlated captures, no dense truth or recovery test',
                run=run.name, seed=exp['noise_seed'], appearance=exp['appearance'], profile=exp['sensor_profile'],
                interval_ns=[hold['start_ns'],hold['end_ns']], captures=dict(Counter(f['robot_id'] for f in frames)),
                order=list(by_id), inputs=hashes, route_sha=sha(run/'route.json'), evaluation_sha=sha(evidence/'evaluation.json'),
                matcher=recipe, opencv=cv2.__version__, numpy=np.__version__, quota=2,
                code={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('benchmark_alignment.py'),
                      *(APP/n for n in (*MATCHER,'collab_backend.py','collab_discriminating_views.py',
                                        'collab_material_evidence.py','collab_provisional.py',
                                        'collab_object_retrieval.py','collab_alignment_policy.py')))},
                pairs=len(grid), verified=len(bounds), certified_false=len(wrong),
                min_translation_error_lower_bound_m=min(bounds.values(),default=None),
                tolerance_m=SCORING['max_translation_m'], arms=arms,
                material_veto=dict(vetoed=len(vetoed), false_vetoed=len(wrong & vetoed), arms=material))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = run(args.run, args.evidence)
    with args.out.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')

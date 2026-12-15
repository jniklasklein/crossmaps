"""Historical twin-room controls for frozen-prefix transfer experiments.

Four clean, completed Nov 24 recordings with hold guards. The controls are
overlapping slices of the same routes, *not* independent trials. No new model
inference. The archive has only the last part of Gazebo's pose stream: abstain
on missing truth unless a guarded distance bound proves an error or the same
directed measurement has an unambiguous archived verdict.
"""
from collections import Counter
import json
from pathlib import Path

import numpy as np

import s3e_replay as e9
from s3e_replay import ev
from collab_evaluation import associate, mount

RUNTIME = Path(__file__).resolve().parents[1] / '.runtime'
RUNS = ('20261124-145751-10174', '20261124-145309-9083',
        '20261124-144154-6906', '20261124-144615-6905')


class Reference(dict):
    """Grading sidecar only. No route, loop or world information on frames."""
    def __init__(self):
        super().__init__()
        self.guards = {}
        self.measured = {}
        self.receipt = {}


def grade(reference, q_id, t_id, fit):
    """Score only the supplied directed measurement, never an aligned graph."""
    if not fit['ok']:
        raise ValueError('Rejected geometry is not a scored link')
    estimate = ev.rigid(fit['T_target_source'])
    q, t = reference[q_id], reference[t_id]
    if q is not None and t is not None:
        delta = ev.error(estimate, np.linalg.inv(t) @ q)
        return 'correct' if ev.grade(delta) else 'wrong'
    if q_id in reference.guards and t_id in reference.guards:
        # Camera separation >= distance between measured arrivals minus
        # drift, allowed arrival deviations and mount lever arms on both sides.
        (a, da), (b, db) = reference.guards[q_id], reference.guards[t_id]
        bound = np.linalg.norm(a-b) - da - db - np.linalg.norm(estimate[:3, 3])
        if bound > ev.SCORING['max_translation_m']:
            return 'wrong'
    remembered = reference.measured.get((q_id, t_id))
    # Do not transfer a prior score through inversion: translation errors
    # need not be equal under inversion if rotations differ.
    if remembered and np.array_equal(estimate, remembered[0]):
        return remembered[1]
    return 'unscored'


def _contains(window, f):
    return all(window['start_ns'] <= f[k] <= window['end_ns']
               for k in ('stamp_ns', 'rgb_stamp_ns'))


def _reference(frames, route, scene, truth, evaluation, state):
    ref = Reference()
    samples = {r: [(s['stamp_ns'], ev.rigid(s['T_world_base'])) for s in rows]
               for r, rows in truth['robots'].items()}
    mounts = {r: mount(scene['robots'][r]['camera_optical']) for r in samples}
    for f in frames:
        robot, key = f['robot_id'], f['id']
        pose = associate(samples[robot], f['stamp_ns'])
        ref[key] = None if pose is None else pose @ mounts[robot]
        for w in route['windows']:
            if w['kind'] in ('alias_negative', 'rendezvous') and _contains(w, f):
                xy = np.array(w['arrival_xy_yaw'][robot][:2])
                radius = (route['hold_guard_position_m'] + route['position_tolerance_m']
                          + np.linalg.norm(mounts[robot][:3, 3]))
                ref.guards[key] = xy, radius
    scores = evaluation['loops']
    if (scores['translation_threshold_m'] != ev.SCORING['max_translation_m']
            or scores['rotation_threshold_deg'] != ev.SCORING['max_rotation_deg']):
        raise ValueError('Historical scoring boundaries changed')
    loops = [e for e in state['constraints'].values() if e['kind'] == 'loop']
    active = [e for e in loops if e['active']]
    if scores['accepted_evaluated'] == len(active) and scores['accepted_correct'] == 0:
        for edge in active:
            key = edge['source_frame'], edge['target_frame']
            ref.measured[key] = ev.rigid(edge['T_targetcamera_sourcecamera']), 'wrong'
    # Per-window scores count unique verified pairs with BOTH stamps in
    # that window. Require the complete matching inventory and unanimity.
    for w in evaluation['benchmark']['windows']:
        ids = {f['id'] for f in frames if w['start_ns'] <= f['stamp_ns'] <= w['end_ns']}
        rows = [e for e in loops if e['source_frame'] in ids and e['target_frame'] in ids]
        counts = w['counts']
        unique = {frozenset((e['source_frame'], e['target_frame'])) for e in rows}
        if (len(unique) != len(rows) or len(rows) != counts['verified']
                or counts['unscored_verified'] or not rows):
            continue
        for verdict in ('correct', 'wrong'):
            if counts[verdict+'_verified'] == len(rows):
                for edge in rows:
                    key = edge['source_frame'], edge['target_frame']
                    if key in ref.measured and ref.measured[key][1] != verdict:
                        raise ValueError('Inconsistent archived verdicts')
                    ref.measured[key] = ev.rigid(edge['T_targetcamera_sourcecamera']), verdict
    return ref


def _load(run, evidence):
    files = (run/'experiment.json', run/'route.json', run/'world/scene.json',
             run/'truth.json', evidence/'evaluation.json', evidence/'state.json')
    exp, route, scene, truth, evaluation, state = (json.loads(p.read_bytes()) for p in files)
    bench = evaluation['benchmark']
    coverage = evaluation['coverage']
    if (any(x['run_id'] != run.name for x in (exp, route, truth, evaluation, bench))
            or exp['scenario'] != 'twin_rooms_v1' or exp['sensor_profile'] != 'clean'
            or exp['protocol_hash'] != bench['experiment']['protocol_hash']
            or route['status'] != 'completed' or bench['status'] != 'completed'
            or evaluation['status'] != 'ready' or coverage['missing']
            or not bench['complete_telemetry'] or not bench['protocol_clean']
            or any(c.get('operator_decision') for c in state['constraints'].values())
            or truth['rejected_packets']
            or (not truth['valid'] and truth['error'] != 'Ground-truth collector stopped')):
        raise ValueError('Require a complete, untouched clean twin trial')
    for w, label in zip(route['windows'], bench['windows'], strict=True):
        if (not w['completed'] or label['status'] != 'closed'
                or any(w[k] != label[k] for k in ('id', 'kind', 'start_ns', 'end_ns'))):
            raise ValueError('Route timing disagreement')
    ids = {k for s in state['sessions'].values() for k in s['keyframe_ids']}
    frames, trimmed = [], 0
    for path in evidence.glob('frame-*.npz'):
        with np.load(path, allow_pickle=False) as data:
            f = json.loads(data['metadata'].item())
            if path.name != f"frame-{f['id']}.npz" or f['id'] not in ids:
                raise ValueError('Unbound input')
            ids.remove(f['id'])
            if f['stamp_ns'] > route['windows'][-1]['end_ns']:
                trimmed += 1
                continue
            for key in ('rgb', 'depth', 'K', 'T_local_camera', 'global_descriptor'):
                f[key] = data[key]
            for i, surface in enumerate(f['surfaces']):
                for field in ('dino', 'clip', 'points_camera', 'capture_dino'):
                    name = f's{i}_{field}'
                    array = data[name] if name in data else None
                    surface[field] = array if array is not None and array.size else None
            f.update(epoch=0, input_sha256=ev.sha(path))
            frames.append(f)
    if (ids or len(frames) != coverage['keyframes']
            or len({f['source_id'] for f in frames}) != 2
            or len({f['feature_space_id'] for f in frames}) != 1):
        raise ValueError('Incomplete or incompatible evidence')
    frames.sort(key=lambda f: (f['received_monotonic'], f['robot_id'], f['id']))
    for f in frames:
        f['arrival_s'] = f['received_monotonic'] - frames[0]['received_monotonic']
    ref = _reference(frames, route, scene, truth, evaluation, state)
    ref.receipt = dict(run=run.name, appearance=exp['appearance'], trimmed_after_finish=trimmed,
                       terminal_sample=evaluation.get('terminal_sample'),
                       metadata_sha256={p.name: ev.sha(p) for p in files},
                       frames_sha256={f['id']: f['input_sha256'] for f in frames},
                       retained_truth=sum(v is not None for v in ref.values()))
    hold, = [w for w in bench['windows'] if w['kind'] == 'alias_negative']
    if Counter(f['robot_id'] for f in frames if _contains(hold, f)) != hold['retained_captures']:
        raise ValueError('Incomplete alias exposure')
    return frames, route['windows'], ref


def _slices(frames, windows):
    hold, = [w for w in windows if w['kind'] == 'alias_negative']
    gallery = [w for w in windows if w['kind'] == 'rendezvous']
    # Same fixed 5 s after the initial dwell on every recording. Captures
    # the scripted turn before leaving the two physically disjoint rooms.
    turn = dict(hold, end_ns=hold['end_ns']+5_000_000_000)
    yield 'hold', [f for f in frames if _contains(hold, f)]
    yield 'turn', [f for f in frames if _contains(turn, f)]
    yield 'route', frames
    yield 'gallery', [f for f in frames if any(_contains(w, f) for w in gallery)]


def _schedule(frames, cache, workers):
    ids = {f['id']: n for n, f in enumerate(frames)}
    named = {(ids[q], ids[t]): (q, t) for q, t in ev.jobs(frames)}
    missing = [pair for pair, names in named.items() if names not in cache]
    for pair, fit in e9.verify(frames, missing, workers).items():
        cache[named[pair]] = fit
    return ({p: cache[n] for p, n in named.items()}, {p: i for i, p in enumerate(named)})


def cases(runtime=RUNTIME, workers=5):
    """E9 pose survey, then E8 top-two directed schedule per held-out slice."""
    ev.policy()
    for name in RUNS:
        runtime = Path(runtime)
        evidence = runtime/'archived-recordings'/('benchmark-'+name)/'evidence'
        frames, windows, ref = _load(runtime/name, evidence)
        cache = {}
        for label, inputs in _slices(frames, windows):
            selected, _ = e9.survey(inputs)
            with ev.worker_settings(len(selected)):
                grid, order = _schedule(selected, cache, workers)
            yield f"twin_{name.split('-')[-1]}_{label}", selected, grid, order, ref

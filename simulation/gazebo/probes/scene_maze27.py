"""E27 retained Gazebo inputs. Only the two judge functions load reference data.

The five complete drives use the E2 native RGB-D grid. A grid is a private
memo of the pair function, NOT a shortlist. A caller must only consult it for
requests it has already selected and paid for. Negative clips are cold starts;
the E14 bounds can disprove a pose, never establish a successful alignment.
"""
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from alignment_pairs import (APP, MATCHER, SCORING, all_pairs, freeze, geometry,
                             load_cutoff, plain, read, sha, worker_settings)
from benchmark_alignment import ground_truth, load_grid
from collab_evaluation import rigid


GAZEBO = Path(__file__).resolve().parents[1]
RUNTIME = GAZEBO / '.runtime'
VERIFY = dict(min_inliers=12, min_overlap=.25, max_rmse=.065, matcher_mode='auto')

# E2 SHA-256 of input identity + generator + ordered native measurement rows.
# Exclude only the header's list of unrelated working-tree modules. Don't load
# E2 reports (which include truth and prior scores) during prediction.
MAZE = {
    '20261129-124043-21109': 'd2b50cf31fedf15ab76e715acd23079dacf16fe6c4a5fd091bdb47d7dbcd0b0b',
    '20261129-135930-25713': 'bceaf0b50cf006cd655e7c9b54f42f8100736cacafaef827f3ae31ae490ba046',
    '20261130-112831-46640': '1601997df1524c121a803c45bf4788554815ad499f558008fcfc6854f1042be8',
    '20261130-132824-53854': '7621b4affe7e56255557d1dcf33702e3383a5dbd1034b11277b3b706884b0105',
    '20261130-133838-55392': '0ab8fda6a165968850f195fbce6385194d1c68c23e9b5e51d6ec6e786c3b3f85',
}

# Archived clips, in integer tenths of a simulator second. Apply both time
# boundaries to both stamps. No route pose, label or event enters a frame.
TWINS = {
    '20261124-145751-10174': (16, 369, 875),
    '20261124-145309-9083': (14, 367, 876),
    '20261124-144154-6906': (15, 365, 869),
    '20261124-144615-6905': (15, 368, 919),
}
CLIPS = {
    'twin_' + run.split('-')[-1] + '_' + kind: (run, lo*10**8, hi*10**8)
    for run, (start, end, exit_at) in TWINS.items()
    for kind, lo, hi in (('hold', start, end), ('moving', exit_at - 350, exit_at - 100))
}


def names():
    return [*MAZE, *CLIPS]


def _digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _measurements(path):
    header, rows = path.read_bytes().split(b'\n', 1)
    meta = json.loads(header)
    del meta['baseline']
    return hashlib.sha256(json.dumps(meta, sort_keys=True).encode()+b'\n'+rows).hexdigest()


def _maze(name, bank):
    run = RUNTIME / name
    evidence = APP / '.runtime/collaboration' / ('benchmark-'+name) / 'evidence'
    path = bank / (name+'.jsonl')
    if not path.exists():
        bank.mkdir(parents=True, exist_ok=True)
        freeze(run, evidence, path, workers=4)
    if _measurements(path) != MAZE[name]:
        raise ValueError('Different E2 observations, verifier or measurement rows')
    frames, _, identity = load_cutoff(run, evidence)
    if identity['matcher'] != VERIFY:
        raise ValueError('Different verifier thresholds')
    return frames, load_grid(path, identity, frames), dict(
        cutoff=identity['cutoff'], inputs=_digest(identity['inputs']), measurements=MAZE[name])


def _evidence(run):
    return RUNTIME / 'archived-recordings' / ('benchmark-'+run) / 'evidence'


def _clip(name):
    run, lo, hi = CLIPS[name]
    frames, hashes = [], {}
    for path in _evidence(run).glob('frame-*.npz'):
        with np.load(path, allow_pickle=False) as data:
            frame = json.loads(data['metadata'].item())
            if not all(lo <= frame[key] <= hi for key in ('stamp_ns', 'rgb_stamp_ns')):
                continue
            key = frame['id']
            if key in hashes or path.name != 'frame-'+key+'.npz':
                raise ValueError('Duplicate or mismatched frame')
            hashes[key] = sha(path)
            for k in ('rgb', 'depth', 'K', 'T_local_camera', 'T_camera_base', 'points_camera',
                      'colors', 'global_descriptor', 'geometry_descriptor'):
                frame[k] = data[k] if k in data and data[k].size else None
            for i, patch in enumerate(frame['surfaces']):
                for field in ('dino', 'clip', 'points_camera', 'capture_dino'):
                    k = f's{i}_{field}'
                    value = data[k] if k in data else None
                    patch[field] = value if value is not None and value.size else None
            frames.append(frame)
    frames.sort(key=lambda f: (f['received_monotonic'], f['robot_id'], f['id']))
    for f in frames:
        f['arrival_s'] = f['received_monotonic'] - frames[0]['received_monotonic']
    # Tiny grids (12–42 checks each). Recompute independent of historical
    # decisions rather than importing a prior graph or trusting an old label.
    pairs = list(all_pairs(frames))
    with worker_settings(len(frames)), ThreadPoolExecutor(4) as pool:
        checks = pool.map(lambda p: geometry.verify_rgbd(*p, **VERIFY), pairs)
        grid = {(q['id'], t['id']): v for (q, t), v in zip(pairs, checks, strict=True)}
    return frames, grid, dict(inputs=_digest(hashes), measurements=_digest(plain(list(grid.values()))))


def _order(frames):
    sources = {}
    for f in frames:
        if sources.setdefault(f['robot_id'], f['source_id']) != f['source_id']:
            raise ValueError('Mixed local sessions')
        rigid(f['T_local_camera'])
    if (len(set(sources.values())) != 2 or len(sources) != 2
            or len({f['feature_space_id'] for f in frames}) != 1
            or len({f['id'] for f in frames}) != len(frames)
            or any(not np.isfinite(f['arrival_s']) for f in frames)
            or np.any(np.diff([f['arrival_s'] for f in frames]) < 0)):
        raise ValueError('Invalid receipt stream')
    return _digest([(f['id'], f['robot_id'], f['stamp_ns'], f['arrival_s']) for f in frames])


def load(name, bank):
    """Return receipt-ordered observations, native pair memo and blind receipt."""
    if name not in MAZE and name not in CLIPS:
        raise ValueError('Unknown recording')
    frames, grid, receipt = _maze(name, Path(bank)) if name in MAZE else _clip(name)
    receipt.update(name=name, order=_order(frames), frames=len(frames), pairs=len(grid),
                   matcher=VERIFY.copy(), opencv=cv2.__version__, numpy=np.__version__,
                   code={p: sha(APP/p) for p in MATCHER})
    return frames, grid, receipt


def reference(name, frames, receipt):
    """Judge only. Return camera truth at exposure, or None for a negative clip."""
    if name != receipt['name'] or receipt['order'] != _order(frames):
        raise ValueError('Wrong prediction receipt or score order')
    if name in CLIPS:
        return None
    run = RUNTIME / name
    audit = read(GAZEBO / 'baselines/object-guided-context-20261215' / (name+'-context.json'))
    if (receipt['measurements'] != audit['measurements'] or receipt['cutoff'] != audit['cutoff']
            or sha(run/'probe-keyframe-truth.json') != audit['truth']
            or sha(run/'probe-estimator-cutoff.json') != audit['cutoff']):
        raise ValueError('Wrong maze reference')
    return ground_truth(run, frames, receipt)


def negative_bounds(name, frames, receipt):
    """Judge only. Return E14 camera discs, not a surrogate ground-truth pose."""
    from challenge_twins import _load, _contains
    from dense_twins import negative_reference

    if name not in CLIPS or reference(name, frames, receipt) is not None:
        raise ValueError('Not a negative clip')
    run, lo, hi = CLIPS[name]
    folder, evidence = RUNTIME/run, _evidence(run)
    views, windows, hold_ref = _load(folder, evidence)
    hold, leave = windows[:2]
    if (hold['kind'] != 'alias_negative' or leave['id'] != 'exit_rooms'
            or (hold['start_ns'], hold['end_ns'], leave['start_ns']) != tuple(t * 10**8 for t in TWINS[run])):
        raise ValueError('Changed twin windows')
    subset = [v for v in views if _contains(dict(start_ns=lo, end_ns=hi), v)]
    hashes = {f['id']: f['input_sha256'] for f in subset}
    old = read(GAZEBO / 'baselines/object-guided-dense-20261215/moving-baseline.json')
    saved = old['twin_'+run.split('-')[-1]+'_moving']['receipt']
    if (hold_ref.receipt['metadata_sha256'] != saved['metadata']
            or [f['id'] for f in subset] != [f['id'] for f in frames]
            or _digest(hashes) != receipt['inputs']):
        raise ValueError('Unbound E14 negative clip')
    ref = hold_ref
    if name.endswith('_moving'):
        if saved['inputs'] != hashes:
            raise ValueError('Changed moving episode')
        ref = negative_reference(views, leave, folder, evidence)
    return {k: ref.guards[k] for k in hashes}


def classify(bounds, qid, tid, T_target_source):
    """A support bound can prove a misalignment, never prove correctness."""
    (a, da), (b, db) = bounds[qid], bounds[tid]
    lower = np.linalg.norm(a-b) - da - db - np.linalg.norm(rigid(T_target_source)[:3, 3])
    return 'wrong' if lower > SCORING['max_translation_m'] else 'unknown'

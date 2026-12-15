"""E11: correlated three-stream stress tests from four historical twin routes.

Use each native A+B recording and, in turn, either camera stream of every
other recording as C. These are NOT simultaneous agents or independent
trials. Sensors, scene geometry and routes repeat. Frames have unique source
exposures but even different sensors' traversals can render byte-identical
RGB-D. Keep all exposures and report exact repeat groups in the sidecar.
"""
from itertools import permutations, zip_longest
import json
from pathlib import Path

import challenge_twins as twin
from challenge_twins import grade
from s3e_replay import ev, survey, verify, FLEET


def _inventory(runtime):
    """Require one common world geometry and compatible sensor/feature sets."""
    runs, measured = {}, {}
    shapes, spaces, worlds = {}, set(), set()
    for name in twin.RUNS:
        run = runtime/name
        exp = json.loads((run/'experiment.json').read_bytes())
        worlds.add(exp['scene_geometry_hash'])
        frames, windows, ref = twin._load(run, runtime/'archived-recordings'/('benchmark-'+name)/'evidence')
        cuts = {label: rows for label, rows in twin._slices(frames, windows) if label != 'route'}
        for f in frames:
            if f['id'] in measured:
                raise ValueError('Duplicate frame ID across recordings')
            measured[f['id']] = ev.geometry._measured_key(f)
            sig = (f['calibration_id'], f['rgb'].shape, f['depth'].shape, f['K'].tobytes())
            if shapes.setdefault(f['robot_id'], sig) != sig:
                raise ValueError('Incompatible historical sensor')
            spaces.add(f['feature_space_id'])
        runs[name] = cuts, ref
    if len(worlds) != 1 or len(spaces) != 1 or set(shapes) != set(FLEET[:2]):
        raise ValueError('Historical streams do not share world geometry or features')
    return runs, measured


def _interleave(primary, donor, original):
    """Round robin by within-stream receipt rank; no cross-trial clock sync."""
    streams = [[dict(f) for f in primary if f['robot_id'] == r] for r in FLEET[:2]]
    streams.append([dict(f, robot_id=FLEET[2]) for f in donor if f['robot_id'] == original])
    for rows in streams:
        if (not rows or len({(f['source_id'], f['session_id']) for f in rows}) != 1
                or any(a['stamp_ns'] >= b['stamp_ns'] or a['rgb_stamp_ns'] >= b['rgb_stamp_ns']
                       for a, b in zip(rows, rows[1:]))):
            raise ValueError('Missing or non-chronological stream')
    frames = [f for row in zip_longest(*streams) for f in row if f is not None]
    if (len({f['id'] for f in frames}) != len(frames)
            or len({f['source_id'] for f in frames}) != 3
            or len({f['session_id'] for f in frames}) != 3):
        raise ValueError('Reused capture or acquisition session')
    return frames


def _reference(frames, original, refs, measured):
    ref = twin.Reference()
    ids = {f['id'] for f in frames}
    for base in refs:
        ref.update({k: base[k] for k in ids if k in base})
        ref.guards.update({k: base.guards[k] for k in ids if k in base.guards})
        # Never transplant an archived verdict to a new pair across runs.
        ref.measured.update({k: v for k, v in base.measured.items() if set(k) <= ids})
    groups = {}
    for i, f in enumerate(frames):
        groups.setdefault(measured[f['id']], []).append(i)
    ref.receipt = dict(
        correlated_replay=True, interleave='within-stream rank, A then B then C',
        recordings=[{k: r.receipt[k] for k in ('run', 'appearance', 'metadata_sha256')} for r in refs],
        third_original=original, unique_rgbd_k=len(groups),
        repeat_groups=[g for g in groups.values() if len(g) > 1],
        retained_truth=sum(v is not None for v in ref.values()))
    return ref


def _schedule(frames, measured, cache, workers):
    ids = {f['id']: i for i, f in enumerate(frames)}
    order = {(ids[q], ids[t]): n for n, (q, t) in enumerate(ev.jobs(frames))}
    # Frozen geometry uses (RGB, depth, K) and orders its inputs canonically
    # by robot ID. Include both roles to respect reversal after relabelling.
    # Cache only native measurements, never context, votes or outcomes.
    keys = [(f['robot_id'], measured[f['id']]) for f in frames]
    missing = {}
    for q, t in order:
        key = keys[q], keys[t]
        if key not in cache:
            missing.setdefault(key, (q, t))
    if missing:
        fits = verify(frames, missing.values(), workers)
        cache.update({k: fits[p] for k, p in missing.items()})
    return {(q, t): cache[keys[q], keys[t]] for q, t in order}, order


def cases(runtime=twin.RUNTIME, workers=4):
    """Every ordered run pair × both donor sides × three overlapping cuts."""
    ev.policy()
    runs, measured = _inventory(Path(runtime))
    cache = {}
    for left, right in permutations(runs, 2):
        primary, base = runs[left]
        donor, source = runs[right]
        for original in FLEET[:2]:
            for label in ('hold', 'turn', 'gallery'):
                frames, _ = survey(_interleave(primary[label], donor[label], original))
                with ev.worker_settings(len(frames)):
                    grid, order = _schedule(frames, measured, cache, workers)
                ref = _reference(frames, original, (base, source), measured)
                name = f"trio_{left.split('-')[-1]}_{right.split('-')[-1]}{original[-1]}_{label}"
                yield name, frames, grid, order, ref

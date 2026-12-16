"""E25 · Prefix-only landmark and texture submaps, never per-drive smoothing.

An upright must be supported by observations inside the trailing window.
Earlier detection IDs provide only lineage; later observations cannot revise
membership or geometry at a previously released centre.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from full_data import file_hash
from paired_metrics import gravity
from paired_prepare import CAMERA_FLU, ORDER


WINDOWS = {'near': (15., 50), 'wide': (30., 150)}


def clusters(records):
    """E13 association on consecutive detections (frame, ordinal, x, y, w, h, count)."""
    groups, active = [], {}
    for k, row in enumerate(records):
        i = int(row[0])
        active = {j: group for j, group in active.items() if i - records[group[-1], 0] <= 4}
        options = [(np.linalg.norm(row[2:4]-records[group, 2:4].mean(axis=0)), j)
                   for j, group in active.items() if i > records[group[-1], 0]]
        distance, idx = min(options, default=(1., None))
        if distance < .45:
            groups[idx].append(k)
        else:
            group = [k]
            active[len(groups)] = group
            groups.append(group)
    return groups


def lineage(records):
    """Assign immutable detection provenance in chronological order, not a global ID."""
    tags = np.empty((len(records), 2), dtype=np.int64)
    for group in clusters(records):
        tags[group] = records[group[0], :2]
    return tags


def landmarks(records, labels, poses, L, radius):
    """Repeat E13 clustering on this window alone, then E19 local graph construction."""
    choices = []
    for group in clusters(records):
        if len(group) < 2:
            continue
        rows = records[group]
        idx = rows[:, 0].astype(int)
        viewpoints = poses[idx, :3, 3]
        height = rows[:, 5].max()
        if (height < .9 or
                np.linalg.norm(viewpoints[:, None] - viewpoints[None, :], axis=2).max() < .12):
            continue
        xy = np.median(rows[:, 2:4], axis=0)
        anchor = np.linalg.norm(viewpoints[:, :2]-xy, axis=1).argmin()
        xyz = (np.array([*xy, viewpoints[anchor, 2]])-L[:3, 3]) @ L[:3, :3]
        if np.linalg.norm(xyz) >= radius:
            continue
        node = np.array([*xyz, np.median(rows[:, 4]), height])
        # Segmentation at a window edge can change ownership. Keep the
        # dominant prefix owner for de-duplication, never as evidence.
        owner = Counter(map(tuple, labels[group])).most_common(1)[0][0]
        choices.append((node, tuple(map(int, idx)), tuple(map(int, owner))))
    keep = []
    for item in sorted(choices, key=lambda x: -len(x[1])):
        if all(np.sum((item[0][:2]-other[0][:2])**2) >= .75**2 for other in keep):
            keep.append(item)
    keep = sorted(keep, key=lambda x: np.linalg.norm(x[0][:3]))[:40]
    return dict(nodes=np.array([v[0] for v in keep], float).reshape(-1, 5),
                support=[v[1] for v in keep], owners=[v[2] for v in keep])


def snapshot(k, elapsed, poses, rows, tags, points, source):
    """Trailing time and space windows. Duplicate release times do not admit later frames."""
    L = gravity(poses[k] @ CAMERA_FLU)
    maps = {}
    for name, (radius, seconds) in WINDOWS.items():
        first = elapsed.searchsorted(elapsed[k]-seconds*10**9)
        lo, hi = rows[:, 0].searchsorted([first, k+1])
        part = landmarks(rows[lo:hi], tags[lo:hi], poses, L, radius)
        a, b = source.searchsorted([first, k+1])
        xyz = (points[a:b]-L[:3, 3]) @ L[:3, :3]
        valid = np.sum(xyz**2, axis=1) < radius**2
        if len(part['nodes']):
            tree = cKDTree(part['nodes'][:, :2])
            valid &= tree.query(xyz[:, :2], distance_upper_bound=.6)[0] >= .6
        ids = np.flatnonzero(valid)+a
        maps[name] = dict(part, xyz=xyz[valid], ids=ids, index=source[ids])
    return maps


def paths(job, name):
    return {'centres': job/'data'/name/'index.json',
            'source': job/'raw'/name/'manifest.json',
            **{s: job/s/(name+'.npz') for s in ('nominal','motion','detections','corners')}}


def archive(job, name, raw):
    return job/('parts_raw' if raw else 'parts')/(name+'.npz')


def snapshots(inputs, raw=False):
    meta = json.loads(inputs['centres'].read_bytes())
    if meta['motion_hash'] != file_hash(inputs['motion']):
        raise ValueError('Different centre trajectory')
    with np.load(inputs['motion'], allow_pickle=False) as m, np.load(
            inputs['detections'], allow_pickle=False) as det, np.load(
            inputs['corners'], allow_pickle=False) as corners, np.load(
            inputs['nominal'], allow_pickle=False) as nom:
        t = m['t_ns']
        release = m['release_ns']
        elapsed = m['elapsed_ns']
        corrected, nominal = m['T_local_camera'], m['raw_camera']
        if (not np.array_equal(nom['raw_camera'], nominal)
                or not np.array_equal(corrected[:, :3, :3], nominal[:, :3, :3])
                or not np.array_equal(t, det['t_ns']) or not np.array_equal(t, meta['stamps'])
                or np.any(np.diff(t) <= 0) or np.any(np.diff(elapsed) < 0)
                or np.any(release < t) or not np.array_equal(release-t[0], elapsed)
                or det['source'].item() != file_hash(inputs['source'])
                or det['nominal'].item() != file_hash(inputs['nominal'])):
            raise ValueError('Detection/motion mismatch')
        poses = nominal if raw else corrected
        rows, source = det['rows'], corners['index']
        points = corners['raw_xyz' if raw else 'xyz']
        codes = corners['desc']
        if (np.any(np.diff(rows[:, 0]) < 0) or np.any(np.diff(source) < 0)
                or not np.isin(source, corners['ids']).all()
                or len(codes) != len(source) or len(points) != len(source)
                or any(np.any((i < 0) | (i >= len(t))) for i in [source, rows[:, 0]])
                or not np.allclose(corners['xyz']-corners['raw_xyz'],
                                   (corrected[:, :3, 3]-nominal[:, :3, 3])[source])):
            raise ValueError('Incorrect or unordered features')
        rows[:, 2:4] += poses[rows[:, 0].astype(int), :2, 3]
    tags = lineage(rows)
    result = {}
    for c in meta['centres']:
        k = c['index']
        if (t[k] != c['t'] or elapsed[k] != c['elapsed_ns'] or c['key'] in result
                or release[k] != c['release_ns'] or not np.array_equal(c['camera'], corrected[k])):
            raise ValueError('Changed observation index or camera')
        result[c['key']] = snapshot(k, elapsed, poses, rows, tags, points, source)
    return result, codes


def export(job, name, raw=False):
    inputs = paths(job, name)
    records, codes = snapshots(inputs, raw)
    # Store descriptor data once per drive. Never search outside each
    # centre's explicitly enumerated IDs when loading the archive.
    labels = {}
    arrays = {}
    counts = {}
    for family in WINDOWS:
        entries = [v[family] for v in records.values()]
        labels[family] = [[k, item['owners'], item['support'], len(item['ids'])]
                          for k, item in zip(records, entries)]
        for field in ('nodes', 'ids', 'index', 'xyz'):
            arrays[family+'_'+field] = np.concatenate([r[field] for r in entries])
        counts[family] = [len(arrays[family+'_'+field]) for field in ('nodes', 'ids')]
    output = archive(job, name, raw)
    output.parent.mkdir(exist_ok=True)
    pending = output.with_suffix('.partial')
    with pending.open('xb') as f:
        np.savez(f, hashes=json.dumps({k: file_hash(v) for k, v in inputs.items()}),
                 raw=bool(raw), labels=json.dumps(labels), desc=codes, **arrays)
    if output.exists():
        raise FileExistsError(output)
    pending.rename(output)
    print(name, 'nominal' if raw else 'calibrated', len(records), 'centres',
          counts, '[uprights, texture points]', flush=True)


def load(job, name, raw=False):
    """Return {centre key: {'near'|'wide': ...}}. IDs are local to the given drive."""
    job = Path(job)
    inputs = paths(job, name)
    meta = json.loads(inputs['centres'].read_bytes())
    result = {c['key']: {} for c in meta['centres']}
    with np.load(archive(job, name, raw), allow_pickle=False) as data:
        if (bool(data['raw']) != bool(raw) or
                json.loads(data['hashes'].item()) != {k: file_hash(v) for k, v in inputs.items()}):
            raise ValueError('Different evidence inputs')
        labels = json.loads(data['labels'].item())
        desc = data['desc'].astype(np.float32)
        desc = np.sqrt(desc/np.maximum(1., desc.sum(axis=1, keepdims=True)))
        for family in WINDOWS:
            if [r[0] for r in labels[family]] != list(result):
                raise ValueError('Missing or unordered centres')
            nodes, ids, index, xyz = [data[family+'_'+k] for k in ('nodes','ids','index','xyz')]
            i, j = 0, 0
            for c, (key, owners, support, n) in zip(meta['centres'], labels[family]):
                selected = ids[j:j+n]
                frames = index[j:j+n]
                if (len(support) != len(owners) or np.any(frames > c['index'])
                        or any(max(s) > c['index'] for s in support)):
                    raise ValueError('Future observation or inconsistent support')
                result[key][family] = dict(nodes=nodes[i:i+len(owners)], ids=selected,
                                           index=frames, xyz=xyz[j:j+n], desc=desc[selected],
                                           owners=list(map(tuple, owners)),
                                           support=list(map(tuple, support)))
                i, j = i+len(owners), j+n
            if len(nodes) != i or not (len(index) == len(ids) == len(xyz) == j):
                raise ValueError('Feature/owner count mismatch')
    return result


def audit(job, name, raw=False):
    """Rebuild *every* centre with the input suffix physically absent from snapshot()."""
    stored = load(job, name, raw)
    paths_ = paths(job, name)
    with np.load(paths_['motion']) as m, np.load(paths_['detections']) as det, np.load(
            paths_['corners']) as sift:
        elapsed = m['elapsed_ns']
        poses = m['raw_camera' if raw else 'T_local_camera']
        rows = det['rows']
        rows[:, 2:4] += poses[rows[:, 0].astype(int), :2, 3]
        points = sift['raw_xyz' if raw else 'xyz']
        source, desc = sift['index'], sift['desc']
    counts = Counter(centres=len(stored), frames=len(elapsed), detections=len(rows))
    for c in json.loads(paths_['centres'].read_bytes())['centres']:
        k = c['index']
        prefix = rows[rows[:, 0] <= k]
        end = source.searchsorted(k, side='right')
        now = snapshot(k, elapsed[:k+1], poses[:k+1], prefix, lineage(prefix),
                       points[:end], source[:end])
        for win, (_, seconds) in WINDOWS.items():
            saved = stored[c['key']][win]
            replay = now[win]
            for f in ('support', 'owners'):
                if saved[f] != replay[f]:
                    raise ValueError(f'Prefix mismatch: {name}, {k}, {win}, {f}')
            d = desc[:end][replay['ids']].astype(np.float32)
            replay['desc'] = np.sqrt(d / np.maximum(1., d.sum(axis=1, keepdims=True)))
            for f in ('nodes', 'ids', 'index', 'xyz', 'desc'):
                np.testing.assert_array_equal(saved[f], replay[f], err_msg=f'{name} {k} {win} {f}')
            first = elapsed.searchsorted(elapsed[k]-seconds*10**9)
            if (np.any(saved['index'] < first) or any(
                    min(ids) < first for ids in saved['support'])):
                raise ValueError('Expired support')
            counts[win+'_nodes'] += len(saved['nodes'])
            counts[win+'_points'] += len(saved['ids'])
            counts[win+'_ge3'] += int(len(saved['nodes']) >= 3)
            counts[win+'_ge4'] += int(len(saved['nodes']) >= 4)
    print(name, 'nominal' if raw else 'calibrated', 'prefix audit OK', dict(counts), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('--drives', nargs='+', choices=ORDER, default=ORDER)
    cli.add_argument('--raw', action='store_true')
    cli.add_argument('--check-prefixes', action='store_true')
    args = cli.parse_args()
    for drive in args.drives:
        if args.check_prefixes:
            audit(args.job, drive, args.raw)
        else:
            export(args.job, drive, args.raw)
            load(args.job, drive, args.raw)

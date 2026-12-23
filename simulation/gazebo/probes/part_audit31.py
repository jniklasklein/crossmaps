"""E31: paired correspondence audit, independent of the alignment replay.

First freeze both match sets for E30's actual layout-ranked choices at their
*pre-fit* placements. Only then open the judge's camera poses and label maps.
Replica agreement is semantic-ID agreement; only Gazebo labels represent our
physical-instance ontology. The dense geometry diagnostic is neither identity
nor fully held-out data: it excludes the 16 matching samples, not their views.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import cv2
import numpy as np

import collab_correspondence31 as corr
from collab_scene_context import _sample
from inspect_graph_votes import _surfaces, _votes
from inspect_landmark_views import INDOOR, CLIPS, MAZE, _bound, load_scene
from inspect_proposals import Proposals, _raw
import scene_maze27 as sim


SCENES = (*INDOOR, *CLIPS, *MAZE)


def _encode(data):
    return json.dumps(data, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _write(path, data):
    with path.open('xb') as f:
        f.write(_encode(data))


def _read(path, digest=None):
    raw = path.read_bytes()
    if digest and sha256(raw).hexdigest() != digest:
        raise ValueError(f'Seal mismatch: {path}')
    return json.loads(raw)


def _sources():
    paths = [Path(corr.__file__), Path(__file__)]
    paths += [p.with_name(name) for p, names in (
        (paths[0], ('collab_scene_context.py', 'collab_landmarks30.py', 'collab_cached_layout30.py')),
        (paths[1], ('inspect_graph_votes.py', 'inspect_proposals.py', 'inspect_landmark_views.py')))
        for name in names]
    return {p.name: sim.sha(p) for p in paths}


def nominate(frames, pred):
    proposals = Proposals(frames, pred)
    index = {f['id']: f for f in frames}

    @lru_cache(maxsize=8)
    def expanded(key):
        return corr.query(_raw(index[key])).objects

    @lru_cache(maxsize=24)
    def compact(key):
        obj = proposals.features(key).objects
        ids = ([str(s['local_id']) for s, _ in _surfaces(proposals.view(key), obj)]
               if obj is not None else [])
        return obj, ids

    checks = []
    step = 0
    for q, _, targets in pred['G']['queries']:
        for t in targets:
            step += 1
            trace = proposals.trace(q, t)
            if trace['reason'] != 'ranked':
                continue
            T = np.linalg.inv(index[t]['local']) @ (trace['placement'] @ index[q]['local'])
            left, ids = compact(q)
            right, peer = compact(t)
            old = set()
            if left is not None and right is not None:
                old = {(ids[i], peer[j]) for i, j, _ in _votes(left, right, T)}
            current = expanded(q)
            report = corr.correspond(current, right, T)
            rows = []
            for match in report.pairs:
                src = str(current.parts[match.i]['local_id'])
                dst = peer[match.j]
                if match.legacy != ((src, dst) in old):
                    raise ValueError('Wrong legacy flag')
                rows.append([src, dst, bool(match.legacy), bool(match.expanded)])
            if {tuple(row[:2]) for row in rows if row[2]} != old:
                raise ValueError('An E30 correspondence was lost')
            if len({tuple(row[:2]) for row in rows}) != len(rows):
                raise ValueError('Duplicate correspondence')
            checks.append(dict(check=step, q=q, t=t, rows=rows))
    return checks


def predict(indoor, runs, mazes, output):
    code = _sources()
    inventory = {}
    for name in SCENES:
        folder = (mazes if name in MAZE else runs) / name
        seal = _read(folder / 'seal.json')
        pred = {k: _read(folder / (k+'.json'), seal['hashes'][k]) for k in ('G', 'S', 'CL')}
        frames = load_scene(name, indoor, sim.RUNTIME, receipt=seal['inputs'])
        checks = nominate(frames, pred)
        inventory[name] = dict(seal=sim.sha(folder/'seal.json'), checks=checks)
        print(name, len(checks), sum(len(c['rows']) for c in checks), flush=True)
    if code != _sources():
        raise ValueError('Code changed during prediction')
    packet = dict(code=code, recordings=inventory)
    _write(output/'pairs.json', packet)
    _write(output/'pairs.seal.json', {'sha256': sim.sha(output/'pairs.json')})


def dense_points(frame, points):
    """Use the original depth-supported interior minus the 16 samples in the affinity kernel."""
    points = np.asarray(points, dtype=np.float64)
    points = points[np.isfinite(points).all(axis=1) & (points[:, 2] > .12) & (points[:, 2] <= 12)]
    good, near, far, _ = _sample(frame, points)
    points = points[good & (np.maximum(abs(near-points[:, 2]), abs(far-points[:, 2])) < .05)]
    if not len(points):
        return points, points
    used = points[np.arange(16) * len(points) // 16]
    keep = ~np.any(np.all(points[:, None] == used[None], axis=-1), axis=1)
    return points, np.unique(points[keep], axis=0)


def geometry(a, b):
    """Independent reference poses, bidirectional 5 cm support. No visibility assumption."""
    from scipy.spatial import cKDTree
    if min(len(a), len(b)) < 8:
        return 'unknown'
    ab = np.mean(cKDTree(b).query(a)[0] <= .05)
    ba = np.mean(cKDTree(a).query(b)[0] <= .05)
    if min(ab, ba) >= .25:
        return 'support'
    if max(ab, ba) < .05:
        return 'disjoint'
    return 'unknown'


def dominant(labels):
    """At least eight pixels and 80% of *all* support, including unlabelled pixels."""
    if len(labels) < 8:
        return None
    label, n = Counter(map(int, labels)).most_common(1)[0]
    return label if label > 0 and n >= 8 and n >= .8*len(labels) else None


def agreement(a, b):
    if a is None or b is None:
        return 'unknown'
    return 'agree' if a == b else 'disagree'


def cohort(name):
    if name in CLIPS:
        return 'twins'
    if name in MAZE:
        return 'maze'
    return 'aria' if name.startswith('room') else 'replica'

def judge_inputs(name, frames, receipt, archives, stack):
    """No label or reference access while identifying correspondences."""
    if name in MAZE:
        import object_truth
        rows = []
        for f in frames:
            with _bound(*f.features) as d:
                row = json.loads(d['metadata'].item())
            row.update(T_local_camera=f['local'], arrival_s=f['time'])
            rows.append(row)
        gt = sim.reference(name, rows, receipt)
        sdf = sim.RUNTIME/name/'world/crossmaps_lab.sdf'
        scene = object_truth.ObjectTruth.from_sdf(sdf, physical_surfaces=True)
        return gt, lambda f: scene.label(f['depth'], f['K'], gt[f['id']]), dict(
            sdf=sim.sha(sdf), renderer=sim.sha(Path(object_truth.__file__)))
    from indoor_evaluate28 import reference
    from replica28 import _directory
    tracks = reference(name)
    metadata = {k: sha256(np.array(v, dtype='<f8').tobytes()).hexdigest()
                for k, v in tracks.items()}
    packet = _read(sim.GAZEBO/'baselines/object-guided-landmarks-20261217/scores.json')
    if metadata != packet['results'][name]['reference']:
        raise ValueError('Different indoor camera references')
    gt = {f['id']: tracks[f['robot']][int(f['id'].split('_')[-1])] for f in frames}
    if cohort(name) == 'aria':
        return gt, lambda _: None, dict(poses=metadata)
    archive = stack.enter_context(ZipFile(archives/(name+'.zip')))

    def label(f):
        root = _directory(Path(name), f['robot'])
        filename = f"{int(f['id'].split('_')[-1]):06d}.png"
        # Require the release RGB to be identical, not just matching filenames.
        def decode(kind):
            raw = archive.read(str(root/kind/filename))
            return cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if not np.array_equal(decode('rgb')[:, :, ::-1], f['rgb']):
            raise ValueError('Semantic release frame differs from camera')
        image = decode('semantic')
        if image.dtype != np.uint16 or image.shape != f['depth'].shape:
            raise ValueError('Unexpected semantic image')
        return image

    return gt, label, dict(poses=metadata)


def project(points, K, labels):
    if labels is None:
        return None
    xyz = points @ K.T
    uv = np.rint(xyz[:, :2]/xyz[:, 2:]).astype(int)
    cols, rows = np.unique(uv, axis=0).T
    return dominant(labels[rows, cols])


def assess(name, frames, receipt, checks, archives):
    with ExitStack() as stack:
        gt, label, meta = judge_inputs(name, frames, receipt, archives, stack)
        labels_hash = {}
        wanted = defaultdict(set)
        for c in checks:
            for a, b, _, _ in c['rows']:
                wanted[c['q']].add(a)
                wanted[c['t']].add(b)
        surfaces = {}
        for f in frames:
            k = f['id']
            if k not in wanted:
                continue
            labels = label(f)
            if labels is not None:
                labels_hash[k] = sha256(labels.tobytes()).hexdigest()
            for part in f['parts']:
                if part['id'] not in wanted[k]:
                    continue
                key = (k, part['id'])
                if key in surfaces:
                    raise ValueError('Ambiguous part ID')
                points, held = dense_points(f, part['points'])
                if len(points) < 8:
                    raise ValueError('Missing raw correspondence support')
                world = held @ gt[k][:3, :3].T + gt[k][:3, 3]
                surfaces[key] = project(points, f['K'], labels), world
        meta['maps'] = sha256(_encode(labels_hash)).hexdigest()
        rows = []
        for c in checks:
            for a, b, old, large in c['rows']:
                x, p = surfaces[c['q'], a]
                y, q = surfaces[c['t'], b]
                rows.append(dict(scene=name, check=c['check'], a=a, b=b, old=old,
                                 expanded=large, query=x, peer=y, label=agreement(x,y),
                                 geometry=geometry(p, q)))
        return rows, meta


def summary(rows):
    def group(items):
        positive = [r for r in items if r['label'] == 'agree']
        return dict(total=len(items), labels=dict(Counter(r['label'] for r in items)),
                    geometry=dict(Counter(r['geometry'] for r in items)),
                    joint=dict(Counter(r['geometry']+'/'+r['label'] for r in items)),
                    ids_per_check=len({(r['scene'], r['check'], r['query']) for r in positive}),
                    ids_per_scene=len({(r['scene'], r['query']) for r in positive}))
    return dict(control=group([r for r in rows if r['old']]), treatment=group(rows),
                added=group([r for r in rows if not r['old']]),
                size=group([r for r in rows if r['expanded']]),
                constrained=group([r for r in rows if not (r['old'] or r['expanded'])]))


def score(indoor, runs, mazes, output, archives):
    seal = _read(output/'pairs.seal.json')['sha256']
    payload = _read(output/'pairs.json', seal)
    if set(payload['recordings']) != set(SCENES) or payload['code'] != _sources():
        raise ValueError('Inconsistent methods or recording set')
    counts, records, hashes = {}, defaultdict(list), {}
    for name in SCENES:
        folder = (mazes if name in MAZE else runs) / name
        saved = payload['recordings'][name]
        receipt = _read(folder/'seal.json', saved['seal'])['inputs']
        # Bind the experiments back to the original results before judging.
        baseline = sim.GAZEBO/'baselines/object-guided-landmarks-20261217'
        scored = _read(baseline/('maze.json' if name in MAZE else 'scores.json'))
        if scored['results'][name]['seal'] != saved['seal']:
            raise ValueError('Wrong baseline seal')
        checks = saved['checks']
        counts[name] = len(checks)
        if not checks:
            records[cohort(name)].extend([])
            continue
        frames = load_scene(name, indoor, sim.RUNTIME, receipt=receipt)
        rows, hashes[name] = assess(name, frames, receipt, checks, archives)
        records[cohort(name)].extend(rows)
        print(name, len(rows), summary(rows)['added'], flush=True)
    by_scene = {name: summary([r for r in records[cohort(name)] if r['scene']==name]) for name in SCENES}
    totals = {group: summary(rows) for group, rows in records.items()}
    return dict(seal=seal, code=payload['code'], scenes=by_scene, cohorts=totals, checks=counts,
                references=hashes, sample=[r for r in records['replica']
                    if r['scene']=='Apart-0' and r['check']==414])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['predict', 'score', 'check'])
    for p in ('indoor', 'runs', 'mazes', 'output'):
        parser.add_argument(p, type=Path)
    parser.add_argument('--archives', type=Path)
    args = parser.parse_args()
    roots = args.indoor, args.runs, args.mazes, args.output
    if args.stage == 'predict':
        predict(*roots)
    else:
        if not args.archives:
            parser.error('Supply original semantic ZIP folder with --archives')
        data = score(*roots, args.archives)
        target = args.output/'parts.json'
        if args.stage == 'check':
            if data != _read(target):
                raise ValueError('Changed part scores')
        else:
            _write(target, data)


if __name__ == '__main__':
    main()

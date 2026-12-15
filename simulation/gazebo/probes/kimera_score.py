"""E15 scoring only. No estimator sees the CSVs or motion calibration."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation
from collab_evaluation import error, rigid
from roman_adapter import GT_GAP_NS, T_DEPTH_COLOR, Trajectory

FLU_RDF = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
NOMINAL = FLU_RDF @ T_DEPTH_COLOR
BASE = Path(__file__).resolve().parents[1] / 'baselines/object-guided-dense-20261215'


def read(path):
    return json.loads(path.read_bytes())


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def reference(path):
    with path.open() as stream:
        r = csv.reader(stream)
        if next(r) != ['#timestamp_kf', 'x', 'y', 'z', 'qw', 'qx', 'qy', 'qz']:
            raise ValueError('Expected official WXYZ reference')
        rows = [(int(t), list(map(float, [x, y, z])), list(map(float, [i, j, k, w])))
                for t, x, y, z, w, i, j, k in r]
    return Trajectory(rows, GT_GAP_NS)


def measure(rows, poses, field='T'):
    errors = []
    for row in rows:
        a, b = [poses[i] for i in row['ids']]
        if a is None or b is None:
            errors.append(None)
        else:
            errors.append(error(rigid(row[field]), np.linalg.inv(b) @ a))
    points = [e for e in errors if e is not None]
    passed = sum(int(t <= .10 and r <= 5.) for t, r in points)
    return dict(errors=errors, passed=passed, scored=len(points), unknown=len(rows)-len(points),
                rmse=np.sqrt(np.mean(np.square(points), axis=0)).tolist() if points else None)


def lidar_offset():
    """E10 sensitivity control only: suppose the CSV describes LiDAR poses.

    Same published colour-from-LiDAR as roman_adapter.references. The input
    has already been multiplied by NOMINAL, so undo that first.
    """
    color_lidar = np.eye(4)
    color_lidar[:3, :3] = Rotation.from_quat([-.50795, .522909, -.489745, -.478229]).as_matrix()
    color_lidar[:3, 3] = [.0410363, -.109472, -.0644936]
    return np.linalg.inv(NOMINAL) @ np.linalg.inv(color_lidar)


def variants(rows, poses, X, field='T'):
    return {name: measure(rows, {k: None if m is None else m @ offset
                                 for k, m in poses.items()}, field)
            for name, offset in [('original', np.eye(4)), ('motion', X),
                                 ('lidar_sensitivity', lidar_offset())]}


def demo(folder, X):
    poses = read(folder / 'reference.json')
    results = {}
    for file, arm in (('street', 'local'), ('ground', 'vote'), ('ground', 'disjoint'),
                      ('spacing', 'grid'), ('spacing', 'far')):
        report = read(BASE / (file+'.json'))
        if report['cap'] != 22_528_921:
            raise ValueError('Different cap')
        values = variants(report['rows'], poses, X, arm)
        prior = report['scores']['reference_local' if arm == 'local' else arm]
        if not np.allclose(values['original']['errors'], prior['errors'], atol=1e-8):
            raise ValueError('E14 did not reproduce')
        results[arm] = values
    return results


def run(root, folder, name, out):
    if out.exists():
        raise FileExistsError(out)
    handeye = folder / 'handeye.json'
    X = rigid(read(handeye)['X'])
    report = dict(case=name, calibration=digest(handeye))
    if name == 'demo':
        report['controls'] = demo(root, X)
    else:
        from kimera_trial import CASES, CAP, N, load
        files = [folder / f'{name}-{arm}.json' for arm in ('landmark', 'direct')]
        first, second = map(read, files)
        if first['inputs'] != second['inputs']:
            raise ValueError('Unpaired inputs')
        report.update(predictions={p.name: digest(p) for p in files}, local={}, scores={})
        poses = {}
        for data, spec, robot in zip(first['inputs'], CASES[name], ('rover_a', 'rover_b')):
            route = data['route']
            if route not in ('acl_jackal', 'thoth', 'hathor') or spec[0] != route:
                raise ValueError('Unexpected test route')
            csv_file = root / (route + '.csv')
            ref = reference(csv_file)
            frames, meta = load(root, spec, robot)
            if meta['sha256'] != data['sha256'] or meta['times'] != data['times']:
                raise ValueError('Input digest mismatch')
            keys = []
            for key, t in data['times'].items():
                world = ref.at(t)
                poses[key] = None if world is None else world @ NOMINAL
                if world is not None:
                    keys.append(key)
            if len(keys) < 2:
                raise ValueError('No local reference')
            # Compare motion since the first associated pose. No scale or trajectory fit.
            local = {f['id']: f['T_local_camera'] for f in frames}
            rows = [dict(ids=[k, keys[0]], T=np.linalg.inv(local[keys[0]]) @ local[k])
                    for k in keys[1:]]
            summary = variants(rows, poses, X)
            report['local'][route] = dict(source=digest(csv_file), associated=len(keys),
                                           original=summary['original']['rmse'],
                                           motion=summary['motion']['rmse'])
        if len(poses) != 2 * N:
            raise ValueError('Unexpected number of inputs')
        for trial, arm in zip((first, second), ('landmark', 'direct')):
            result = trial['result']
            if not (trial['arm'] == arm and trial['case'] == name and
                    0 <= result['bytes'] <= trial['cap'] == CAP):
                raise ValueError('Mismatched experiment')
            report['scores'][arm] = variants(result['rows'], poses, X)
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    for arm, scores in report.get('scores', report.get('controls')).items():
        print(name, arm, [(v['passed'], v['scored'], v['unknown'], v['rmse'])
                          for v in scores.values()])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('name')
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))

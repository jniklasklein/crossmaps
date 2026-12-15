"""Sample texture displacements along a traversal, independently of object spacing."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zlib

import numpy as np
from scipy.spatial.transform import Rotation
from dense_ground import blind, consensus, correlation, e9, ev, graph, peak, report, ROOT, tile


def spaced(frames, distance=5.):
    chosen = []
    for frame in frames:
        centre = frame['T_local_camera'][:2, 3]
        if all(np.linalg.norm(centre - c) >= distance for c in chosen) and graph.sidewalk(frame):
            chosen.append(centre)
            yield frame['id'], centre


def patch(centre):
    P = np.eye(4)
    P[:2, 3] = centre
    return P


def measure(frames, result):
    first, second = sorted({f['robot_id'] for f in frames})
    a = [f for f in frames if f['robot_id'] == first]
    b = [f for f in frames if f['robot_id'] == second]
    lookup = {f['id']: f for f in frames}
    rows = result['rows']

    def leveled(key):
        f = lookup[key]
        return graph.leveled(dict(T=f['T_local_camera'], plane=graph.sidewalk(f)))

    # The existing E13 packets already include the pose and plane of each anchor.
    pairs = [(leveled(r['ids'][0]), leveled(r['ids'][1])) for r in rows]
    priors = [q @ r['upright'] @ np.linalg.inv(p) for (p, q), r in zip(pairs, rows)]
    centres = np.stack([p[:2, 3] for p, q in pairs])
    targets = np.stack([f['T_local_camera'][:2, 3] for f in b])
    fields = []
    votes = []
    sent = 0
    for key, centre in spaced(a):
        # Stream all regularly spaced tiles, not just those the receiver can use.
        image, _ = tile(a, key)
        packet = zlib.compress(centre.astype('<f8').tobytes() + image.tobytes(), 1)
        result['bytes'] += 4 + len(packet)
        if result['bytes'] > result['cap']:
            raise ValueError('Over budget')
        sent += 1
        raw = zlib.decompress(packet)
        c = np.frombuffer(raw, '<f8', count=2)
        source = np.frombuffer(raw, np.int8, offset=16).reshape(image.shape)
        i = int(np.argmin(np.linalg.norm(centres - c, axis=1)))
        pose = priors[i] @ patch(c)
        d = np.linalg.norm(targets - pose[:2, 3], axis=1)
        j = int(np.argmin(d))
        if d[j] > 2.5 or not graph.sidewalk(b[j]):
            continue
        target, _ = tile(b, b[j]['id'])
        field = correlation(source, target, patch(-targets[j]) @ pose)
        score, rival, shift = peak(field)
        votes.append(dict(ids=[key, b[j]['id']], prior=i, score=score,
                          runner=rival, shift=shift, x=c, y=targets[j]))
        fields.append(field)
    result.update(sent=sent, votes=votes, shift=consensus(fields))
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_matrix([v[:3, :3] for v in result['tilt']]).mean().as_matrix()
    for (p, q), G, r in zip(pairs, priors, rows):
        far = [i for i, v in enumerate(votes) if np.linalg.norm(v['x'] - p[:2, 3]) > 10
               and np.linalg.norm(v['y'] - q[:2, 3]) > 10]
        r['far'] = far
        for arm, shift in [('grid', result['shift']), ('far', consensus([fields[i] for i in far]))]:
            r[arm] = np.linalg.inv(q) @ patch(shift) @ G @ p
            r[arm + '_shared'] = mount @ r[arm] @ np.linalg.inv(mount)


def run(folder, out):
    if out.exists():
        raise FileExistsError(out)
    frozen = json.loads((ROOT / 'roman-dense.json').read_bytes())
    if ev.sha(folder / 'adapter.json') != frozen['adapter']:
        raise ValueError('Different captures')
    frames = e9.load(folder, features=False)
    result = blind(frames, frozen['budgets']['cold']['bytes'])
    if [r['ids'] for r in result['rows']] != [r['ids'] for r in frozen['result']['estimates']]:
        raise ValueError('Different anchors')
    measure(frames, result)
    result['sha256'] = sha256(json.dumps(ev.plain(result), sort_keys=True, allow_nan=False).encode()).hexdigest()
    labels = json.loads((folder / 'reference.json').read_bytes())
    print(result['bytes'], result['sent'], len(result['votes']), result['shift'])
    result['scores'] = {}
    for arm in ('grid', 'grid_shared', 'far', 'far_shared'):
        score = report(result['rows'], labels, arm)
        result['scores'][arm] = score
        print(arm, score.get('rmse'), score.get('passed'))
    with out.open('x') as stream:
        json.dump(ev.plain(result), stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))

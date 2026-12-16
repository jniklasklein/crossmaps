"""E16 blind layout registration on all unordered cross-run centre pairs.

No labels, gate changes, semantic features or test-specific fallback. Transfer
the source archive once per encounter; every solver can use every centre.
"""
from hashlib import sha256
from itertools import combinations
import argparse
import json
from pathlib import Path
import zlib

import numpy as np

from kimera_trial import CAP
from mv_roman_graph import decode, proposal
from paired_clipper import solve, METHODS
from paired_metrics import gravity
from paired_prepare import ORDER, dumps


def read_run(root, name):
    folder = root / name
    data = json.loads((folder / 'index.json').read_bytes())
    payload = (folder / 'tracks.bin').read_bytes()
    if data['name'] != name or sha256(payload).hexdigest() != data['track_hash']:
        raise ValueError('Mismatched sensor archive')
    tracks = decode(payload)['objects']
    centres = data['centres']
    times = data['stamps']
    for i, c in enumerate(centres):
        c['name'] = name
        c['K'] = np.array(c['K'])
        c['body'] = np.array(c['body'])
        c['camera'] = np.array(c['camera'])
        c['level_camera'] = np.linalg.inv(gravity(c['body'])) @ c['camera']
        lo = centres[i-1]['t'] - 50*10**9 if i else -np.inf
        hi = centres[i+1]['t'] + 50*10**9 if i+1 < len(centres) else np.inf
        c['objects'] = local_objects(c['body'], tracks, times, lo, hi)
    return data


def local_objects(body, tracks, times, lo, hi):
    """E13 has planar tracks, so all methods receive z=0. No true heights."""
    T = np.linalg.inv(gravity(body))
    objects = []
    for track in tracks:
        if times[track['ids'][0]] > hi or times[track['ids'][-1]] < lo:
            continue
        xy = T[:2, :2] @ track['xy'] + T[:2, 3]
        if np.linalg.norm(xy) < 15.:
            objects.append(dict(xy=xy, width=track['width'], height=track['height']))
    return sorted(objects, key=lambda x: np.linalg.norm(x['xy']))[:40]


def transmit(run):
    records = [[c['key'], c['objects']] for c in run['centres']]
    packet = zlib.compress(dumps(records).encode(), 1)
    restored = dict(json.loads(zlib.decompress(packet)))
    for group in restored.values():
        for obj in group:
            obj['xy'] = np.array(obj['xy'])
    return restored, len(packet)+4


def cloud(group):
    pts = np.array([o['xy'] for o in group]).reshape(-1, 2)
    return np.column_stack((pts, np.zeros(len(pts))))


def register(target, source):
    d = proposal(source, target)  # E13 transforms first into second
    best = d.get('best')
    result = {}
    T = None
    if best:
        T = np.eye(4)
        T[:2, :2], T[:2, 3] = best['R'], best['t']
    n = len(best['pairs']) if best else 0
    result['layout'] = dict(T=T if d['accepted'] else None, n=n if d['accepted'] else 0)
    # This is NOT a second proposed matcher. Expose the raw assignment for
    # the paper's pre-threshold retrieval and for attributing rejected fits.
    result['pre_gate'] = dict(T=T, n=n)
    for name in METHODS:
        pose, matches = solve(cloud(target), cloud(source), name)
        result[name] = dict(T=pose, n=len(matches))
    return result, dict(width=d.get('width'), rmse=d.get('rmse'),
                        score=best['score'] if best else None,
                        rival=d['rival']['score'] if d.get('rival') else 0.)


def compare(root, names, out):
    if out.exists() or len(set(names)) != len(names) or len(names) < 2:
        raise ValueError('Specify distinct runs and fresh output')
    runs = [read_run(root, name) for name in names]
    records, traffic = [], []
    for first, second in combinations(runs, 2):
        remote, sent = transmit(second)
        for t in first['centres']:
            for s in second['centres']:
                fits, diagnostics = register(t['objects'], remote[s['key']])
                records.append(dict(keys=[t['key'], s['key']], fits=fits, diagnostics=diagnostics))
        # As in E15 reserve a 256 B reply for every comparison, even misses.
        cost = sent + 256*len(first['centres'])*len(second['centres'])
        if cost > CAP:
            raise ValueError('Archive outside E15 cap')
        traffic.append(dict(runs=[first['name'], second['name']], archive=sent, bytes=cost))
    with out.open('x') as out_file:
        out_file.write(dumps(dict(inputs={run['name']: run['sha256'] for run in runs},
                                  traffic=traffic, rows=records))+'\n')
    print(len(records), 'centre pairs', max(t['bytes'] for t in traffic), 'peak bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--names', nargs='+', choices=ORDER, default=ORDER)
    compare(**vars(parser.parse_args()))

"""CrossMaps E17 front end: one cold local semantic mapper per complete route.

Use the E16 features and public submap spacing. The geometric comparison uses
the original E13 tracks. The separate common-input semantic comparison hands
*exactly* CrossMaps' 3D surfaces to the ROMAN solver, not its original front end.
"""
from pathlib import Path
import argparse
from hashlib import sha256
import json
import math
from unittest.mock import patch

import numpy as np

from annex_score import surfaces
from full_data import file_hash, write
from full_roman import shape
from paired_images import frame
from paired_metrics import gravity
from paired_objects import read_run
from paired_prepare import ORDER


def extent(xy):
    """Keep the original cell origin modulo 30 m; reserve the full sensor range."""
    limit = float(np.max(np.abs(xy))) + 10.
    return 320. + 60. * max(0, math.ceil((limit-160.)/30.))


def extract(dest):
    from s3e_extract import features
    import collab_perception
    fleet = collab_perception.PerceptionFleet
    xy = []
    for file in sorted((dest/'captures').glob('*.npz')):
        with np.load(file, allow_pickle=False) as data:
            xy.append(data['T_local_camera'][:2, 3])
    size = extent(xy)

    def bounded(cfg):
        cfg['perception']['parameters']['grid_size_m'] = size
        return fleet(cfg)

    with patch.object(collab_perception, 'PerceptionFleet', bounded):
        features(dest)
    write(dest/'extent.json', dict(side_m=size, maximum_xy_m=float(np.max(np.abs(xy))),
                                   outside_old_grid=int(np.sum(np.max(np.abs(xy),axis=1)>=160))))


def capture(root, name, dest):
    run = read_run(root, name)
    folder = dest/'captures'
    folder.mkdir(parents=True)
    for i, c in enumerate(run['centres']):
        if file_hash(root/name/(c['key']+'.npz')) != c['sha256']:
            raise ValueError('Modified centre exposure')
        image = frame(root, c)
        with (folder/(c['key']+'.npz')).open('xb') as f:
            np.savez_compressed(f, rgb=image['rgb'][..., ::-1], depth=image['depth'],
                                K=c['K'], T_local_camera=c['camera'], robot='rover_a',
                                stamp_ns=int(c['t']-run['stamps'][0]+1), index=i,
                                epoch=ORDER.index(name), block=ORDER.index(name))
    extract(dest)


def load_frames(root, name, survey):
    run = read_run(root, name)
    block = ORDER.index(name)
    for i, c in enumerate(run['centres']):
        key = c['key']
        a = survey/'captures'/(key+'.npz')
        b = survey/'features'/(key+'.npz')
        rgbd = frame(root, c)
        with np.load(a, allow_pickle=False) as data:
            if (int(data['epoch']) != block or
                    not np.array_equal(data['rgb'][..., ::-1], rgbd['rgb']) or
                    not np.array_equal(data['depth'], rgbd['depth'], equal_nan=True) or
                    not np.array_equal(data['K'], c['K']) or
                    not np.array_equal(data['T_local_camera'], c['camera'])):
                raise ValueError('Centre frame mismatch')
        with np.load(b, allow_pickle=False) as packet:
            meta = json.loads(packet['metadata'].item())
            if (meta['id'] != key or meta['input_sha256'] != file_hash(a)
                    or meta['robot_id'] != 'rover_a'):
                raise ValueError('Feature association mismatch')
            yield dict(**rgbd, source_id=name, session_id=name, index=i,
                       calibration_id=sha256(c['K'].tobytes()).hexdigest()[:16],
                       feature_space_id=meta['feature_space_id'],
                       global_descriptor=packet['global_descriptor'],
                       feature_hash=file_hash(b), T_local_camera=c['camera'],
                       surfaces=surfaces(meta, packet, name, block))


def tracks(frames):
    """Fixed local IDs only. No spatial merging, no aligned or true poses."""
    groups = {}
    for f in frames:
        T = f['T_local_camera']
        for s in f['surfaces']:
            if s.get('recognition_only') or not .3 <= s['quality'] <= 1:
                continue
            p, v = s['points_camera'], s['clip']
            if p is None or v is None or not np.isfinite(v).all() or np.linalg.norm(v) == 0:
                continue
            p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > 0)]
            if len(p) < 3:
                continue
            owner = ('entity', s['entity_id']) if s['entity_id'] else ('part', s['local_id'])
            groups.setdefault(owner, []).append((p @ T[:3, :3].T + T[:3, 3], v, f['stamp_ns']))
    result = []
    for group in groups.values():
        points, vectors, times = zip(*group)
        p = np.vstack(points)
        descriptor = shape(p)
        if descriptor is None:
            continue
        result.append(dict(centre=p.mean(axis=0), shape=descriptor,
                           embedding=np.mean(vectors, axis=0), start=min(times), end=max(times)))
    return result, len(groups)


def submaps(centres, items):
    """As in E16, now 3D: 15 m radius, closest 40, ±50 s beyond neighbours."""
    maps = {}
    for i, c in enumerate(centres):
        T = np.linalg.inv(gravity(c['body']))
        lo = centres[i-1]['t'] - 50*10**9 if i else -np.inf
        hi = centres[i+1]['t'] + 50*10**9 if i+1 < len(centres) else np.inf
        group = []
        for obj in items:
            if obj['end'] < lo or obj['start'] > hi:
                continue
            pos = T[:3, :3] @ obj['centre'] + T[:3, 3]
            if np.linalg.norm(pos) < 15:
                group.append(dict(centre=pos, embedding=obj['embedding'], shape=obj['shape']))
        maps[c['key']] = sorted(group, key=lambda x: np.linalg.norm(x['centre']))[:40]
    return maps


def export(root, name, survey):
    bank = list(load_frames(root, name, survey))
    if len({f['feature_space_id'] for f in bank}) != 1:
        raise ValueError('Mixed encoders')
    items, total = tracks(bank)
    maps = submaps(read_run(root, name)['centres'], items)
    write(root/name/'landmarks.json', maps)
    write(root/name/'features.json', dict(total=total, valid=len(items),
          maps=file_hash(root/name/'landmarks.json'), features={f['id']:f['feature_hash'] for f in bank}))
    print(name, len(bank), 'centre frames', len(items), '/', total, 'usable object tracks')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('name', choices=ORDER)
    cli.add_argument('survey', type=Path)
    cli.add_argument('--extracted', action='store_true')
    args = cli.parse_args()
    if not args.extracted:
        capture(args.root, args.name, args.survey)
    export(args.root, args.name, args.survey)

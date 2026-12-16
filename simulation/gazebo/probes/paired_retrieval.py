"""Blind E16 archive ranking with the existing object dictionary and DINO control."""
from hashlib import sha256
from pathlib import Path
import argparse
import json

import numpy as np

from paired_prepare import ORDER, dumps
from paired_objects import read_run
from paired_images import frame


def survey(root, out):
    """Reuse E9 offline extraction; a distinct cold session for each traversal."""
    from s3e_extract import features
    captures = out/'captures'
    captures.mkdir(parents=True)
    index = 0
    for block, name in enumerate(ORDER):
        run = read_run(root, name)
        for c in run['centres']:
            f = frame(root, c)
            index += 1
            with (captures/(c['key']+'.npz')).open('xb') as stream:
                np.savez_compressed(stream, rgb=f['rgb'][..., ::-1], depth=f['depth'],
                                    K=f['K'], T_local_camera=c['camera'], robot='rover_a',
                                    stamp_ns=c['t']-run['stamps'][0]+1, index=index,
                                    epoch=block, block=block)
    features(out)


def rank(root, survey_dir, out):
    """Cold start every index. Retain the best ten peer frames per query."""
    from annex_score import surfaces
    from collab_object_retrieval import MODES, ObjectIndex
    from collab_retrieval_exchange import _GlobalIndex

    result = dict(inputs={}, centres={}, bytes={}, hits={})
    indices = {}
    spaces = set()
    for block, name in enumerate(ORDER):
        run = read_run(root, name)
        result['inputs'][name] = run['sha256']
        result['bytes'][name] = {'global': 0, 'objects': 0}
        indices[name] = (_GlobalIndex(), ObjectIndex())
        for c in run['centres']:
            key = c['key']
            capture = survey_dir/'captures'/(key+'.npz')
            feature = survey_dir/'features'/(key+'.npz')
            original = frame(root, c)
            with np.load(capture, allow_pickle=False) as data:
                if (int(data['epoch']) != block or
                        not np.array_equal(data['rgb'][..., ::-1], original['rgb']) or
                        not np.array_equal(data['depth'], original['depth'], equal_nan=True) or
                        not np.array_equal(data['K'], c['K']) or
                        not np.array_equal(data['T_local_camera'], c['camera'])):
                    raise ValueError('Different centre exposure')
            with np.load(feature, allow_pickle=False) as packet:
                meta = json.loads(packet['metadata'].item())
                if (meta['id'] != key or meta['input_sha256'] != sha256(capture.read_bytes()).hexdigest()):
                    raise ValueError('Feature association mismatch')
                spaces.add(meta['feature_space_id'])
                f = dict(id=key, robot_id=name, source_id=name, feature_space_id=meta['feature_space_id'],
                         global_descriptor=packet['global_descriptor'], surfaces=surfaces(meta, packet, name, block))
            result['centres'][key] = dict(route=name, sha256=sha256(feature.read_bytes()).hexdigest(),
                                          patches=len(f['surfaces']))
            for label, idx in zip(('global', 'objects'), indices[name]):
                idx.add(f)
                result['bytes'][name][label] += 4 + len(idx.encode(key))
    if len(spaces) != 1:
        raise ValueError('Mismatched feature encoders')
    for key, row in result['centres'].items():
        name = row['route']
        result['hits'][key] = {}
        for mode in ('global', *MODES):
            arm = int(mode != 'global')
            hits = []
            for other in ORDER:
                if other != name:
                    hits.extend(indices[name][arm].rank(key, indices[other][arm], mode))
            best = sorted(hits, key=lambda x: (-x[1], x[0]))[:10]
            result['hits'][key][mode] = [target for target, _ in best]
    with out.open('x') as stream:
        stream.write(dumps(result)+'\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('survey_dir', type=Path)
    cli.add_argument('--out', type=Path)
    args = cli.parse_args()
    if args.out:
        rank(args.root, args.survey_dir, args.out)
    else:
        survey(args.root, args.survey_dir)

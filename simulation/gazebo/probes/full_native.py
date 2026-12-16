"""Attach the upstream ROMAN map to the same fixed centres as CrossMaps."""
import argparse
from pathlib import Path
import numpy as np

from full_data import file_hash, write
from full_semantic import submaps
from paired_objects import read_run
from paired_prepare import ORDER


def _validate_source(data, run):
    """Prevent accidentally assigning another drive's map to these centres."""
    expected = dict(owner=run['name'], frames=len(run['stamps']), origin_ns=run['stamps'][0],
                    motion_sha256=run['motion_hash'], input_sha256=run['sha256'],
                    manifest_sha256=run['diagnostic']['raw_manifest'])
    if any(key not in data or data[key].item() != value for key, value in expected.items()):
        raise ValueError('ROMAN map does not belong to this sensor and motion archive')


def convert(root, name, segments, dest):
    run = read_run(root,name)
    first_ns = run['stamps'][0]
    with np.load(segments, allow_pickle=False) as data:
        _validate_source(data, run)
        keys = ['linearity','planarity','scattering','volume']
        shapes = np.column_stack([data[k] for k in keys])
        points, vectors = data['center'], data['semantic_descriptor']
        a, b = data['first_seen'], data['last_seen']
        if (a.ndim!=1 or a.shape!=b.shape or np.any(a>b) or not np.isfinite([a,b]).all() or
                np.any(a<-.01) or np.any(b>(run['stamps'][-1]-first_ns)*1e-9+.01)
                or points.shape!=(len(a),3) or not np.isfinite(points).all()
                or vectors.shape!=(len(a),768)
                or shapes.shape!=(len(a),4)):
            raise ValueError('Different segment times or feature profile')
        # Add nanosecond offsets using integers: converting the Unix origin
        # to float would move observations across exact submap cutoffs.
        first = first_ns + np.rint(a * 1e9).astype(np.int64)
        last = first_ns + np.rint(b * 1e9).astype(np.int64)
        if not np.isin([first, last], run['stamps']).all():
            raise ValueError('Segment time is not a retained capture')
        objects = []
        for i, shape in enumerate(shapes):
            if (not np.isfinite(shape).all() or np.any(shape<=0) or
                    not np.isfinite(vectors[i]).all() or not np.linalg.norm(vectors[i])):
                continue
            objects.append(dict(centre=points[i],shape=shape,embedding=vectors[i],
                                start=int(first[i]), end=int(last[i])))
    bank = submaps(run['centres'],objects)
    directory = dest/name
    directory.mkdir(parents=True)
    write(directory/'landmarks.json',bank)
    write(directory/'features.json',dict(total=len(a),valid=len(objects),
          maps=file_hash(directory/'landmarks.json'),segments=file_hash(segments)))
    write(directory/'index.json',dict(name=name,sha256=run['sha256'],
          centres=[dict(key=k) for k in bank]))
    print(name,len(objects),'usable native ROMAN tracks of',len(a),flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('name',choices=ORDER)
    cli.add_argument('segments',type=Path)
    cli.add_argument('dest',type=Path)
    convert(**vars(cli.parse_args()))

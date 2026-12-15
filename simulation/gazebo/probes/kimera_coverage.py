"""Post-selection opportunity audit. Near poses are not guaranteed mutual visibility."""
import argparse
import json
from pathlib import Path

import numpy as np
from kimera_score import NOMINAL, read, reference


def coverage(root, folder, name):
    report = read(folder / f'{name}-direct.json')
    X = np.array(read(folder / 'handeye.json')['X'])
    streams = []
    for row in report['inputs']:
        ref = reference(root / (row['route'] + '.csv'))
        values = [ref.at(t) for t in row['times'].values()]
        streams.append(np.stack([v @ NOMINAL @ X if v is not None
                                 else np.full((4, 4), np.nan) for v in values]))
    a, b = streams
    distances = np.linalg.norm(a[:, None, :3, 3]-b[None, :, :3, 3], axis=2)
    angles = np.rad2deg(np.arccos(np.clip(a[:, :3, 2] @ b[:, :3, 2].T, -1., 1.)))
    near = distances <= 2.
    aligned = near & (angles <= 30.)
    attempts = [tuple(x['indices']) for x in report['result']['attempts'] if 'payload' in x]
    return dict(nearest_m=float(np.nanmin(distances)), available=int(np.isfinite(distances).sum()),
                source_near=int(near.any(axis=1).sum()), source_aligned=int(aligned.any(axis=1).sum()),
                checked=len(attempts), checked_aligned=sum(int(aligned[p]) for p in attempts))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('folder', type=Path)
    parser.add_argument('name')
    args = parser.parse_args()
    result = coverage(**vars(args))
    print(args.name, result)
    with (args.folder / (args.name + '-coverage.json')).open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')

"""E25. Create immutable map snapshots at first passage, never by global spacing."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore

from full_data import file_hash, write
from kimera_trial import images
from paired_prepare import CAMERA_FLU, ORDER, centres


def schedule(t, release, elapsed, poses):
    if (len(t) == 0 or poses.shape != (len(t), 4, 4)
            or not np.isfinite(poses).all() or np.any(np.diff(t) <= 0)
            or np.any(release < t) or np.any(np.diff(release) < 0)
            or not np.array_equal(elapsed, release - t[0])):
        raise ValueError('Noncausal input or incompatible clocks')
    return centres(t, poses @ CAMERA_FLU)


def create(job, name):
    cv2.setNumThreads(1)
    path = job/'motion'/(name+'.npz')
    with np.load(path, allow_pickle=False) as m:
        t, release, elapsed, poses = (m[k] for k in ('t_ns', 'release_ns', 'elapsed_ns', 'T_local_camera'))
    selected = schedule(t, release, elapsed, poses)
    raw = job/'raw'/name
    manifest = json.loads((raw/'manifest.json').read_bytes())
    if manifest['owner'] != name or manifest['hz'] != 6:
        raise ValueError('Incorrect archive')
    dest = job/'data'/name
    dest.mkdir(parents=True, exist_ok=True)
    store = get_typestore(Stores.ROS1_NOETIC)
    records, offset = [], 0
    for block in manifest['blocks']:
        part = raw/block['file']
        if file_hash(part) != block['sha256']:
            raise ValueError('Changed raw input')
        with np.load(part, allow_pickle=False) as d:
            for j, stamp in enumerate(d['stamps']):
                if stamp < t[0] or stamp > t[-1]:
                    continue
                i = offset
                offset += 1
                if stamp != t[i]:
                    raise ValueError('Missing or extra exposure')
                if len(records) >= len(selected) or i != selected[len(records)]:
                    continue
                rgb, z, K = images(store, d, j)
                key = f'{name}_{i:05d}'
                archive = dest/(key+'.npz')
                with archive.open('xb') as f:
                    np.savez_compressed(f, rgb=rgb, depth=z)
                records.append(dict(name=name, key=key, index=i, t=int(stamp),
                                    elapsed_ns=int(elapsed[i]), release_ns=int(release[i]),
                                    camera=poses[i], body=poses[i] @ CAMERA_FLU, K=K,
                                    sha256=file_hash(archive)))
    if offset != len(t) or len(records) != len(selected):
        raise ValueError('Incomplete stream')
    index = dest/'index.json'
    pending = dest/'index.partial'
    write(pending, dict(name=name, stamps=t, motion_hash=file_hash(path),
                        samples=len(t), centres=records))
    if index.exists():
        raise FileExistsError(index)
    pending.rename(index)
    print(name, len(t), len(records), flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('name', choices=ORDER)
    create(**vars(cli.parse_args()))

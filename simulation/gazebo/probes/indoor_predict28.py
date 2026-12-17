"""E28 blind input validation and prediction. No labels or scores."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import cv2
import numpy as np

from annex_features import APP, CONFIG
from indoor_motion28 import HZ, STRIDE
from indoor_arms28 import run, sources
from scene_replay27 import digest
from collab_evaluation import rigid

ROOT = Path(__file__).parent
SCENES = ('room0','room1','Office-2','Apart-0','Apart-2')


def fingerprint():
    files = [ROOT / x for x in ('aria_adapter.py', 'replica28.py', 'indoor_motion28.py',
             's3e_motion.py', 's3e_extract.py', 'annex_features.py', 'indoor_features28.py',
             'indoor_predict28.py')]
    files.extend([CONFIG, APP/'collab_perception.py', APP/'collab_config.py'])
    return {**sources(), **{f.name: digest(f) for f in files}}


def patches(meta, packet):
    # Preserve structural exclusions and within-frame owners for context.
    rows = []
    for i, patch in enumerate(meta['surfaces']):
        row = dict(patch)
        for key in ('points_camera','dino','clip'):
            x = packet[f's{i}_{key}']
            row[key] = x if x.size else None
        rows.append(row)
    return rows


def stream(folder, images=True):
    path = folder / 'motion.json'
    motion = json.loads(path.read_bytes())
    if (motion['name'] != folder.name or folder.name not in SCENES
            or motion['status'] != 'complete' or (motion['hz'],motion['stride']) != (HZ,STRIDE)):
        raise ValueError('Wrong motion or clock')
    local, schedule = {}, []
    for a in motion['agents']:
        r, n = a['robot'], a['frames']
        if r in local or a['resets'] or len(a['poses']) != n or not n:
            raise ValueError('Missing or split motion')
        local[r] = np.asarray(a['poses'])
        schedule.extend((i, r, f'{r}_{i:05d}') for i in range(0,n,STRIDE))
    if (set(local) != set(('rover_a','rover_b','rover_c') +
                          (() if folder.name.startswith('room') else ('rover_d',)))):
        raise ValueError('Wrong agent inventory')
    names = {s[2] for s in schedule}
    for side in ('captures','features'):
        if names != {p.stem for p in (folder/side).glob('*.npz')}:
            raise ValueError('Incomplete '+side)
    frames, record, spaces = [], sha256(), set()
    for i,r,key in sorted(schedule):
        cap = folder / 'captures' / (key+'.npz')
        sem = folder / 'features' / cap.name
        stamp = 1_000_000_000 + round(i*1e9/HZ)
        row = dict(id=key,robot_id=r,index=i,arrival_s=(stamp-1_000_000_000)*1e-9)
        cap_sha = digest(cap)
        record.update(bytes.fromhex(cap_sha))
        record.update(bytes.fromhex(digest(sem)))
        if images:
            with np.load(cap,allow_pickle=False) as x, np.load(sem,allow_pickle=False) as f:
                meta = json.loads(f['metadata'].item())
                if (meta['input_sha256'] != cap_sha or meta['id'] != key
                        or r != meta['robot_id'] or r != str(x['robot'])
                        or int(x['epoch']) or int(x['stamp_ns']) != stamp
                        or not np.array_equal(x['K'],motion['K'])
                        or not np.array_equal(x['T_local_camera'],local[r][i])):
                    raise ValueError('Unbound view '+key)
                spaces.add(meta['feature_space_id'])
                row.update(source_id=r+':'+folder.name, session_id=folder.name, stamp_ns=stamp,
                           K=x['K'], T_local_camera=rigid(local[r][i]),
                           rgb=cv2.cvtColor(x['rgb'],cv2.COLOR_RGB2BGR), depth=x['depth'],
                           feature_space_id=meta['feature_space_id'], surfaces=patches(meta,f),
                           global_descriptor=f['global_descriptor'])
        frames.append(row)
    if images and len(spaces)!=1:
        raise ValueError('Incompatible encoders')
    return frames, local, dict(name=folder.name, motion=digest(path),
                               views=record.hexdigest(), adapter=fingerprint())


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('--workers',type=int,default=5)
    args = cli.parse_args()
    frames, _, receipt = stream(args.folder)
    run(args.folder.name, frames, receipt, args.folder/'predictions', args.workers)

"""Read-only camera evidence for the E30 replay inspector.

The indoor adapter stores RGB and local parts separately. Gazebo stores BGR
and parts together. Neither path needs models, a pair grid, or ground truth.
Time is the replay release clock, not a simultaneous sensor timestamp.
"""
from collections.abc import Mapping
from functools import lru_cache
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import re

import numpy as np

import scene_maze27 as sim

INDOOR = ('room0', 'room1', 'Office-2', 'Apart-0', 'Apart-2')
MAZE = tuple(sim.MAZE)
CLIPS = tuple(sim.CLIPS)


def _bound(path, digest):
    """A retained file can be replaced while the viewer is open."""
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError('Recording changed during inspection')
    return np.load(BytesIO(data), allow_pickle=False)


@lru_cache(maxsize=8)
def _images(path, bgr, digest):
    with _bound(path, digest) as data:
        rgb, depth = data['rgb'], data['depth']
    if (depth.ndim != 2 or rgb.shape != (*depth.shape, 3) or
            rgb.dtype != np.uint8 or depth.dtype != np.float32):
        raise ValueError('Invalid recorded RGB-D images')
    if bgr:
        rgb = np.ascontiguousarray(rgb[..., ::-1])
    rgb.flags.writeable = depth.flags.writeable = False
    return {'rgb': rgb, 'depth': depth}


@lru_cache(maxsize=8)
def _parts(path, digest):
    parts = []
    with _bound(path, digest) as data:
        meta = json.loads(data['metadata'].item())
        for i, patch in enumerate(meta['surfaces']):
            xyz = data[f's{i}_points_camera']
            if not xyz.size:
                continue
            if xyz.ndim != 2 or xyz.shape[1] != 3:
                raise ValueError('Invalid recorded surface points')
            xyz.flags.writeable = False
            owner = patch.get('entity_id')
            parts.append(dict(id=str(patch['local_id']), points=xyz,
                              owner=str(owner) if owner is not None else None))
    return parts


class _View(Mapping):
    """Keep calibration and poses hot; decode the native pixels on demand."""

    def __init__(self, row, image, features, time):
        self.meta = dict(id=row['id'], robot=row['robot_id'], time=time,
                         K=row['K'], local=row['T_local_camera'])
        self.image = image
        self.features = features

    def __iter__(self):
        yield from self.meta
        yield from ('rgb', 'depth', 'parts')

    def __len__(self):
        return len(self.meta) + 3

    def __getitem__(self, key):
        if key in ('rgb', 'depth'):
            return _images(*self.image)[key]
        if key == 'parts':
            return _parts(*self.features)
        return self.meta[key]


def _indoor(folder):
    # Same clock and ordered capture/feature digest as indoor_predict28.stream,
    # without materializing a gigabyte of images and semantic descriptors.
    path = folder / 'motion.json'
    motion = json.loads(path.read_bytes())
    if (motion['name'] != folder.name or motion['status'] != 'complete'
            or motion['hz'] != 30 or motion['stride'] != 20):
        raise ValueError('Incompatible indoor replay')
    schedule = []
    for agent in motion['agents']:
        robot = agent['robot']
        if (robot not in ('rover_a', 'rover_b', 'rover_c', 'rover_d')
                or agent['resets'] or len(agent['poses']) != agent['frames']):
            raise ValueError('Invalid indoor source')
        for i in range(0, agent['frames'], motion['stride']):
            schedule.append((i, robot, agent['poses'][i]))
    frames, record = [], sha256()
    for i, robot, pose in sorted(schedule):
        key = f'{robot}_{i:05d}'
        cap = folder / 'captures' / (key + '.npz')
        feat = folder / 'features' / cap.name
        rgb_sha, feat_sha = sim.sha(cap), sim.sha(feat)
        record.update(bytes.fromhex(rgb_sha))
        record.update(bytes.fromhex(feat_sha))
        elapsed = round(i * 1e9 / motion['hz'])
        with np.load(feat, allow_pickle=False) as f, np.load(cap, allow_pickle=False) as c:
            row = json.loads(f['metadata'].item())
            if (row['id'] != key or row['robot_id'] != robot or row['input_sha256'] != rgb_sha
                    or str(c['robot']) != robot or int(c['stamp_ns']) != 10**9 + elapsed
                    or int(c['epoch']) or not np.array_equal(c['K'], motion['K'])
                    or not np.array_equal(c['T_local_camera'], pose)):
                raise ValueError('Mismatched indoor capture: ' + key)
        row.update(K=np.asarray(motion['K']), T_local_camera=np.asarray(pose))
        frames.append(_View(row, (cap, False, rgb_sha), (feat, feat_sha), elapsed * 1e-9))
    return frames, dict(motion=sim.sha(path), views=record.hexdigest())


def _gazebo(name, root):
    # Do not use scene_maze27.load: a missing pair bank there triggers fresh
    # inference. Only the exact retained cut or the two-stamp clip is needed.
    cut = None
    if name in sim.MAZE:
        path = root / name / 'probe-estimator-cutoff.json'
        cut = json.loads(path.read_bytes())
        if (cut['run_id'] != name or cut['kind'] != 'terminal_estimator_geometry'
                or cut.get('manually_edited') or not 1 < len(cut['frames']) <= 512
                or any(not re.fullmatch('[a-f0-9]{20}', key) for key in cut['frames'])):
            raise ValueError('Invalid simulator cutoff')
        folder = sim.APP / '.runtime/collaboration' / ('benchmark-' + name) / 'evidence'
        files = [folder / f'frame-{key}.npz' for key in cut['frames']]
    else:
        run, lo, hi = sim.CLIPS[name]
        folder = root / 'archived-recordings' / ('benchmark-' + run) / 'evidence'
        files = folder.glob('frame-*.npz')

    rows, hashes = [], {}
    for file in files:
        with np.load(file, allow_pickle=False) as data:
            row = json.loads(data['metadata'].item())
            if cut is None and not all(lo <= row[k] <= hi for k in ('stamp_ns', 'rgb_stamp_ns')):
                continue
            key = row['id']
            if key in hashes or file.name != f'frame-{key}.npz':
                raise ValueError('Mismatched simulator frame')
            if cut is not None and cut['frames'][key][:3] != [
                    row['source_id'], row['submap_id'], row['stamp_ns']]:
                raise ValueError('Simulator source does not match cutoff')
            row.update(K=data['K'], T_local_camera=data['T_local_camera'])
        hashes[key] = sim.sha(file)
        rows.append(row)
    rows.sort(key=lambda r: (r['received_monotonic'], r['robot_id'], r['id']))
    frames = []
    for row in rows:
        row['arrival_s'] = row['received_monotonic'] - rows[0]['received_monotonic']
        file = folder / ('frame-' + row['id'] + '.npz')
        digest = hashes[row['id']]
        frames.append(_View(row, (file, True, digest), (file, digest), row['arrival_s']))
    inputs = dict(frames=len(rows), order=sim._order(rows), inputs=sim._digest(hashes))
    if cut is not None:
        inputs['cutoff'] = sim.sha(path)
    return frames, inputs


def load_scene(name, indoor_root, drives_root, *, receipt=None):
    """Return release-ordered camera mappings with native RGB and metric depth.

    indoor_root: E28 directory containing room0/, room1/, Office-2/, etc.
    drives_root: simulation/gazebo/.runtime. Maze payloads live in the
    coordinator's separate collaboration store; twin clips are archived here.
    Pass seal['inputs'] to bind the views to the selected E30 prediction.
    Part IDs and owner IDs are local to the source, not shared labels.
    """
    if name in INDOOR:
        frames, inputs = _indoor(Path(indoor_root) / name)
    elif name in MAZE or name in CLIPS:
        frames, inputs = _gazebo(name, Path(drives_root))
    else:
        raise ValueError('Unknown recorded scene')
    if not frames or len({f['id'] for f in frames}) != len(frames):
        raise ValueError('Missing or duplicate recorded frames')
    if receipt is not None and any(receipt.get(k) != v for k, v in dict(inputs, name=name).items()):
        raise ValueError('Recording does not match the prediction receipt')
    return frames

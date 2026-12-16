"""E17: sensor-only E14 street refinement of an already accepted layout pair.

The seed and result map source -> target in their respective levelled centre
frames. E14 used object-contact cameras and a local upright seed; here the
anchors are the two fixed centre captures. Use only frames from each offline
submap's time window (previous centre - 50 s to next centre + 50 s), never
the other drive to choose local surfaces. This is not a causal live test.

Use dense_street's optical clouds and wire codec and dense_fit.STREET unchanged.
No E15 re-detection of object anchors, ground-texture votes or mount fit.
None means the optional correction failed, NOT a veto of the layout proposal.
"""
from functools import lru_cache
import json
from pathlib import Path

import numpy as np
from rosbags.typesys import Stores, get_typestore

import dense_fit
import dense_street
from full_data import file_hash
from kimera_trial import images
from paired_metrics import gravity
from paired_prepare import CAMERA_FLU, ORDER


def _surface(frames, camera):
    """Streaming equivalent of dense_street.surfaces for one fixed anchor.

    The caller already filters at 4.5 m. Keep only the first point per 35 mm
    voxel in each chunk, then take the same first points and deterministic
    70k cap globally. This avoids holding hundreds of RGB-D views in memory.
    """
    chunks, group = [], []
    inverse = np.linalg.inv(camera)
    for frame in frames:
        local = dense_fit.points(frame, stride=5)
        group.append(dense_fit.transform(local, inverse @ frame['T_local_camera']))
        if len(group) == 32:
            batch = np.vstack(group)
            chunks.append(dense_fit.sample(batch, .035, limit=len(batch)))
            group.clear()
    return dense_fit.sample(np.vstack(chunks + group), .035, 70000)


class _Drive:
    def __init__(self, raw, root, name):
        self.folder, self.name = raw / name, name
        meta = json.loads((root / name / 'index.json').read_bytes())
        diag = meta['diagnostic']
        manifest = self.folder / 'manifest.json'
        motion = root / name / 'motion.npz'
        if (file_hash(manifest) != diag['raw_manifest'] or file_hash(motion) != meta['motion_hash']):
            raise ValueError('Different sensor archive or trajectory')
        archive = json.loads(manifest.read_bytes())
        if archive['owner'] != name or meta['name'] != name or archive['hz'] != 6:
            raise ValueError('Wrong drive or sampling rate')
        with np.load(motion, allow_pickle=False) as data:
            self.stamps = data['t_ns']
            self.poses = data['T_local_camera']
        self.leading = diag['leading']
        self.blocks = archive['blocks']
        lengths = []
        for row in self.blocks:
            if 'frames' in row:
                lengths.append(row['frames'])
            else:  # small E17 prefix archives predate per-block sample counts
                with np.load(self.folder / row['file'], allow_pickle=False) as data:
                    lengths.append(len(data['stamps']))
        self.edges = np.cumsum([0, *lengths])
        if (not np.array_equal(self.stamps, meta['stamps']) or np.any(np.diff(self.stamps) <= 0)
                or self.poses.shape != (len(self.stamps), 4, 4)
                or self.edges[-1] != archive['samples']
                or self.edges[-1] != self.leading + len(self.stamps) + diag['trailing']):
            raise ValueError('Motion does not cover the recorded sensor samples')
        self.centres = meta['centres']
        for c in self.centres:
            idx = c['index']
            if (not 0 <= idx < len(self.stamps) or self.stamps[idx] != c['t']
                    or not np.array_equal(self.poses[idx], c['camera'])
                    or not np.allclose(self.poses[idx] @ CAMERA_FLU, c['body'])):
                raise ValueError('Centre and sensor trajectory disagree')

    def window(self, j):
        centres = self.centres
        xyz = self.poses[:, :3, 3]
        near = np.linalg.norm(xyz - xyz[centres[j]['index']], axis=1) <= 4.5
        if j:
            near &= self.stamps >= centres[j-1]['t'] - 50_000_000_000
        if j+1 < len(centres):
            near &= self.stamps <= centres[j+1]['t'] + 50_000_000_000
        return np.flatnonzero(near)

    def frames(self, indices, store):
        # Index into the original blocks before full_data removed unsupported
        # motion endpoints. Recheck each selected stamp, not just its ordinal.
        original = indices + self.leading
        blocks = np.searchsorted(self.edges, original, side='right') - 1
        for b in np.unique(blocks):
            row = self.blocks[b]
            path = self.folder / row['file']
            if file_hash(path) != row['sha256']:
                raise ValueError('Changed sensor block')
            with np.load(path, allow_pickle=False) as data:
                stamps = data['stamps']
                if data['owner'].item() != self.name:
                    raise ValueError('Different drive')
                for idx in indices[blocks == b]:
                    i = idx + self.leading - self.edges[b]
                    if stamps[i] != self.stamps[idx]:
                        raise ValueError('Frame and motion stamps differ')
                    _, depth, K = images(store, data, i)
                    yield dict(T_local_camera=self.poses[idx], depth=depth, K=K)


class Refiner:
    def __init__(self, raw: Path, root: Path):
        self.store = get_typestore(Stores.ROS1_NOETIC)
        self.lookup = {}
        for name in ORDER:
            if not (root / name).exists():
                continue
            drive = _Drive(raw, root, name)
            for j, c in enumerate(drive.centres):
                if c['key'] in self.lookup:
                    raise ValueError('Duplicate centre key')
                self.lookup[c['key']] = drive, j
        # Per-experiment bounded cache, ~40 MB maximum; no global map state.
        self._get = lru_cache(maxsize=24)(self._load)

    def _load(self, key):
        drive, j = self.lookup[key]
        c = drive.centres[j]
        indices = drive.window(j)
        camera = drive.poses[c['index']]
        xyz = _surface(drive.frames(indices, self.store), camera)
        return xyz, np.linalg.inv(gravity(c['body'])) @ camera, len(indices)

    def refine(self, target_id: str, source_id: str, T_target_source: np.ndarray):
        """Return the supported full SE(3) correction, or None, and diagnostics.

        bytes is incremental source traffic (cloud with 4 B framing and one
        float64 4x4 level-camera sidecar), excluding layout and its reply.
        """
        seed = np.asarray(T_target_source, dtype=float)
        if (seed.shape != (4, 4) or not np.isfinite(seed).all()
                or not np.allclose(seed[3], [0., 0., 0., 1.])
                or not np.allclose(seed[:3,:3].T @ seed[:3,:3], np.eye(3), atol=1e-6)
                or np.linalg.det(seed[:3,:3]) < 0):
            raise ValueError('Expected a finite rigid layout seed')
        if self.lookup[target_id][0] is self.lookup[source_id][0]:
            raise ValueError('Expected centres from different drives')
        target, a, nt = self._get(target_id)
        source, b, ns = self._get(source_id)
        payload = dense_street.encode({source_id: source})
        remote = dense_street.decode(payload)[source_id]
        sidecar = b.astype('<f8').tobytes()
        b = np.frombuffer(sidecar, '<f8').reshape(4, 4)
        camera_seed = np.linalg.inv(a) @ seed @ b
        fit = dense_fit.refine(remote, target, camera_seed, dense_fit.STREET)
        result = a @ fit['T'] @ np.linalg.inv(b) if fit['ok'] else None
        info = {k: v.item() if isinstance(v, np.generic) else v
                for k, v in fit.items() if k != 'T'}
        info.update(source_frames=ns, target_frames=nt, source_points=len(source),
                    target_points=len(target), bytes=4 + len(payload) + len(sidecar))
        return result, info

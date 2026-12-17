"""Causal Kimera Outdoor input for the common scene-guided replay.

Not a rerun of EfficientSAM. The object proxy is an E25 upright, linked to
the actual E26 depth components and independent CLIP crops that supported
it at release. Admit a surface only where the current RGB-D image also
measured it. The geometry verifier sees the original unmasked images.
"""
import json
import os
from pathlib import Path

import numpy as np

from full_data import file_hash
from graph_match25 import load_runs, requests
from graph_parts25 import load as snapshots
from graph_rerank25 import validated_outcomes
from graph_roman26 import semantic
from graph_roman26_parts import memberships
from paired_prepare import CAMERA_FLU, ORDER


VERIFY = dict(min_inliers=12, min_overlap=.25, max_rmse=.065, matcher_mode='auto')
_CACHE_SHA = 'ef042b26bce2d1283d32df6baaeb2ef16c380e51681e3891ef81d6c4eac35ea2'
_VERIFIER = {
    'collab_geometry.py': '6d844fac75b5d53c405a0b652c8e7a79b72264a1fda29806ad1fa36bd0bdf339',
    'collab_visual_matches.py': '2f182e9c7a7d6dc18c0a9f84880b247b5fc25b2533f3aecc6634fbde0f109b7b',
    'collab_pnp.py': 'b0984a1d0a7d43708c30245fc624cb21d6c194feab975b653b6e6e8ae6995f01',
}


def _partial(job, centres):
    """Only reuse a native result for exactly the same ordered pair."""
    root = job/'received'
    blind, rgbd = root/'blind.json', root/'rgbd.json'
    manifest = json.loads(blind.read_bytes())
    base = Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'
    checksums = {file: file_hash(base/file) for file in _VERIFIER}
    if file_hash(rgbd) != _CACHE_SHA or checksums != _VERIFIER:
        raise ValueError('E25 native geometry cache or verifier changed')
    outcomes = validated_outcomes(manifest, json.loads(rgbd.read_bytes()), file_hash(blind), VERIFY)
    if set(outcomes) != set(requests(job, centres, received=True)):
        raise ValueError('Unbound centre outcomes')
    grid = {pair: dict(ok=False) if pose is None else dict(ok=True, T_target_source=pose)
            for pair, pose in outcomes.items()}
    return manifest, grid


def _visible(components, camera, K, depth):
    """Assign each current pixel to at most one past component, by depth."""
    if not components:
        return {}
    cloud = np.concatenate(components)
    owner = np.repeat(np.arange(len(components)), [len(x) for x in components])
    xyz = (cloud-camera[:3, 3]) @ camera[:3, :3]
    keep = (xyz[:, 2] > .3) & (xyz[:, 2] < 6.)
    owner, xyz = owner[keep], xyz[keep]
    h, w = depth.shape
    u, v = np.rint((xyz @ K.T)[:, :2]/xyz[:, 2:]).astype(int).T
    valid = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    u, v, z, owner = u[valid], v[valid], xyz[valid, 2], owner[valid]
    dz = np.abs(depth[v, u]-z)
    good = np.flatnonzero(dz < .05)
    # Stable ties preserve the independent, local ordering of the components.
    ordered = good[np.argsort(dz[good], kind='stable')]
    _, first = np.unique(v[ordered]*w+u[ordered], return_index=True)
    take = ordered[first]
    u, v, owner = u[take], v[take], owner[take]
    current = (np.c_[u, v, np.ones(len(u))] @ np.linalg.inv(K).T)*depth[v, u, None]
    visible = {}
    for i in np.unique(owner):
        hits = np.flatnonzero(owner == i)
        if len(hits) >= 12:
            ids = hits[np.linspace(0, len(hits)-1, min(128, len(hits)), dtype=int)]
            visible[int(i)] = current[ids].astype(np.float32)
    return visible


def _surfaces(c, depth, part, groups, offsets, points, codes):
    """Pool only crops selected by the released trailing snapshot.

    The private crop store is a union over all snapshots. Filtering it by
    timestamp alone would leak which detections survive in later windows.
    """
    records, clouds = [], []
    for group, owner, support in zip(groups, part['owners'], part['support'], strict=True):
        if (tuple(i for i, j in group) != support or min(support) < 0
                or max(support) > c['index'] or not 0 <= owner[0] <= c['index']):
            raise ValueError('Unreleased or changed local observation')
        ids = [offsets[tuple(index)] for index in group]
        clouds.append(np.concatenate([points[i] for i in ids]))
        records.append((owner, ids))
    rows = []
    for i, p in _visible(clouds, c['camera'], c['K'], depth).items():
        owner, ids = records[i]
        rows.append(dict(local_id=str(i), entity_id=f'{owner[0]}:{owner[1]}',
                         quality=len(ids)/(len(ids)+2.), recognition_only=False,
                         dino=None, clip=semantic(codes[ids]).astype(np.float32),
                         points_camera=p))
    return rows


def _drive(job, crops, drive, nominal, corrected, vectors, receipt):
    parts = snapshots(job, drive, raw=True)
    # Regenerate memberships from the E25 trailing window for each centre.
    groups = memberships(job, drive, nominal, parts)
    source, encoded = crops/(drive+'.npz'), crops/(drive+'-clip.npz')
    inputs = dict(parts=file_hash(job/'parts_raw'/(drive+'.npz')),
                  crops=file_hash(source), clip=file_hash(encoded))
    with np.load(source, allow_pickle=False) as data, np.load(encoded, allow_pickle=False) as clip:
        if (data['source'].item() != inputs['parts'] or clip['source'].item() != inputs['crops']
                or json.loads(data['groups'].item()) != groups):
            raise ValueError('Different or unbound upright memberships')
        sizes, codes, xyz = data['sizes'], clip['codes'], data['points']
        points = np.split(xyz, np.cumsum(sizes)[:-1])
        offsets = {tuple(pair):i for i, pair in enumerate(data['ids'])}
        if (len(offsets) != len(sizes) or sum(sizes) != len(xyz)
                or codes.shape != (len(sizes), 768) or not np.isfinite(codes).all()
                or np.any(np.linalg.norm(codes, axis=1) == 0)):
            raise ValueError('Invalid CLIP packet')
    receipt['drives'][drive] = inputs
    for key, windows in groups.items():
        c = nominal[key]
        path = job/'data'/drive/(key+'.npz')
        if file_hash(path) != c['sha256']:
            raise ValueError('Centre image mismatch')
        with np.load(path, allow_pickle=False) as data:
            rgb, depth = data['rgb'], data['depth']
        rows = _surfaces(c, depth, parts[key]['wide'], windows['wide'], offsets, points, codes)
        elapsed = c['elapsed_ns']*1e-9
        yield dict(id=key, source_id=drive, robot_id=drive, session_id=drive,
                   stamp_ns=c['t'], arrival_s=elapsed, received_monotonic=elapsed,
                   feature_space_id='outdoor', global_descriptor=vectors[key],
                   T_local_camera=corrected[key]['camera'], T_camera_base=CAMERA_FLU,
                   K=c['K'], rgb=rgb, depth=depth, surfaces=rows)


def load(name, bank):
    """Read E25's centre schedule and E26's corresponding local crop store."""
    if name != 'outdoor':
        raise ValueError('Expected Outdoor')
    job = Path(bank)
    crops = Path(os.environ['CROSSMAPS_OUTDOOR_CROPS'])
    _, nominal = load_runs(job, raw=True, received=True)
    _, corrected = load_runs(job, raw=False, received=True)
    manifest, grid = _partial(job, corrected)
    dino = job/'results'/'dino.npz'
    if file_hash(dino) != manifest['dino_sha256']:
        raise ValueError('Different global descriptors')
    with np.load(dino, allow_pickle=False) as data:
        vectors = dict(data)
    receipt = dict(adapter=file_hash(Path(__file__)), matcher=VERIFY, verifier=_VERIFIER,
                   cache=_CACHE_SHA, index=manifest['sources'], clocks=manifest['clocks'],
                   dino=manifest['dino_sha256'], drives={})
    frames = [f for n in ORDER for f in _drive(job, crops, n, nominal, corrected, vectors, receipt)]
    frames.sort(key=lambda f:(f['arrival_s'], f['robot_id'], f['id']))
    if {f['id'] for f in frames} != set(corrected):
        raise ValueError('Incomplete centre release stream')
    return frames, grid, receipt


def reference(name, frames, receipt):
    """Evaluation only: bracketed FLU body truth projected to colour optical."""
    from kimera_score import reference as csv_poses
    if name != 'outdoor' or receipt['adapter'] != file_hash(Path(__file__)):
        raise ValueError('Unexpected Outdoor cohort')
    labels = Path(os.environ['CROSSMAPS_OUTDOOR_LABELS'])
    poses = {n:csv_poses(labels/(n+'.csv')) for n in ORDER}
    body_camera = np.linalg.inv(CAMERA_FLU)
    known = {}
    for f in frames:
        body = poses[f['robot_id']].at(f['stamp_ns'])
        if body is not None:
            known[f['id']] = body @ body_camera
    return known

"""E26: add measured shape and OpenAI CLIP to the exact E25 upright snapshots.

No reference input. The released ordinal associations are reconstructed
from the same prefix; entire runs are never reclustered into an object.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from full_data import file_hash, write
from graph_detect25 import _store, nominal
from graph_match25 import bank, load_runs
from graph_parts25 import WINDOWS, clusters
from kimera_trial import images
from paired_prepare import ORDER


def memberships(job, name, frames, parts):
    """Map each E25 window vertex to its exact (image, detection) IDs."""
    with np.load(job/'motion'/(name+'.npz')) as m, np.load(
            job/'detections'/(name+'.npz')) as d:
        elapsed, poses, records = m['elapsed_ns'], m['raw_camera'], d['rows']
    records[:, 2:4] += poses[records[:, 0].astype(int), :2, 3]
    results = {}
    for key, c in frames.items():
        if c['name'] != name:
            continue
        k, L = c['index'], c['level']
        results[key] = {}
        for window, (_, seconds) in WINDOWS.items():
            first = elapsed.searchsorted(elapsed[k]-seconds*10**9)
            lo, hi = records[:, 0].searchsorted([first, k+1])
            rows = records[lo:hi]
            part = parts[key][window]
            groups = {}
            for group in clusters(rows):
                if len(group) < 2:
                    continue
                g = rows[group]
                ids = tuple(g[:, 0].astype(int))
                groups.setdefault(ids, []).append(g)
            vertices = []
            for node, ids in zip(part['nodes'], part['support'], strict=True):
                xy = (L[:3, :3] @ node[:3] + L[:3, 3])[:2]
                matches = [g for g in groups[ids]
                           if np.linalg.norm(np.median(g[:, 2:4], axis=0)-xy) < 1e-6
                           and np.isclose(np.median(g[:, 4]), node[3])
                           and np.isclose(g[:, 5].max(), node[4])]
                if len(matches) != 1 or max(ids) > k:
                    raise ValueError(f'Cannot reconstruct {key} {ids}')
                vertices.append(matches[0][:, :2].astype(int).tolist())
            results[key][window] = vertices
    return results


def visible(bgr, depth, K, T, rows):
    """Recover RGB boxes + measured 3D surfaces for E13 occupied components.

    Recreate the occupancy raster, then look up original components by count
    and radial offset. Check recovered centres against the stored detection.
    """
    z = depth[::2, ::2]
    v, u = np.nonzero((z > .3) & (z < 6))
    points = (np.c_[2*u, 2*v, np.ones(len(u))] @ np.linalg.inv(K).T)*z[v, u, None]
    xyz = points @ T[:3, :3].T
    ok = (xyz[:, 2] > -.16) & (xyz[:, 2] < 1.5) & (abs(xyz[:, :2]).max(1) < 9.5)
    xyz, v, u = xyz[ok], 2*v[ok], 2*u[ok]
    x, y = np.rint(xyz[:, :2]*25).astype(int).T + 240
    grid = np.zeros((480, 480), np.uint16)
    np.add.at(grid, (x, y), 1)
    mask = cv2.dilate((grid >= 3).astype(np.uint8), np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(mask)
    ids = labels[x, y]
    counts = np.bincount(ids)
    for i, j, X, Y, width, height, count in rows:
        hits = []
        for label in np.flatnonzero(counts == count):
            if label == 0:
                continue
            take = ids == label
            p = xyz[take]
            radial = np.median(p[:, :2], axis=0)
            radial /= np.linalg.norm(radial)
            perp = np.array([radial[1], -radial[0]])
            mid = np.percentile(p[:, :2] @ perp, [2, 98]).mean()
            centre = (np.median(p[:, :2] @ radial)+.38*width)*radial + mid*perp
            if np.linalg.norm(centre - [X, Y]) < 1e-6:
                hits.append(take)
        if len(hits) != 1:
            raise ValueError(f'Failed to recover detection {i}/{j}')
        take = hits[0]
        a, b = v[take], u[take]
        crop = bgr[a.min():a.max()+1, b.min():b.max()+1, ::-1].copy()
        yield int(i), int(j), xyz[take]+T[:3, 3], crop


@lru_cache(maxsize=1)
def _detections(job, name):
    with np.load(job/'detections'/(name+'.npz')) as d:
        return d['rows']


def block(task):
    job, name, spec, requested = task
    stamps, poses = nominal(job, name)
    rows = _detections(job, name)
    path = job/'raw'/name/spec['file']
    if file_hash(path) != spec['sha256']:
        raise ValueError('Different source block')
    found = []
    with np.load(path) as src:
        for j, t in enumerate(src['stamps']):
            i = np.searchsorted(stamps, t)
            if i not in requested or stamps[i] != t:
                continue
            rgb, depth, K = images(_store(), src, j)
            lo, hi = rows[:, 0].searchsorted([i, i+1])
            for record in visible(rgb, depth, K, poses[i], rows[lo:hi]):
                if record[1] in requested[i]:
                    found.append(record)
    return found


def tasks(job, name, requested):
    meta = json.loads((job/'raw'/name/'manifest.json').read_bytes())
    for spec in meta['blocks']:
        yield job, name, spec, requested


def extract(job, out, workers):
    out.mkdir(exist_ok=True)
    _, frames = load_runs(job, raw=True, received=True)
    parts = bank(job, True, frames)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for name in ORDER:
            dest = out/(name+'.npz')
            if dest.exists():
                continue
            start = perf_counter()
            groups = memberships(job, name, frames, parts)
            requested = {}
            for data in groups.values():
                for items in data.values():
                    for group in items:
                        for i, j in group:
                            requested.setdefault(i, set()).add(j)
            points, crops = {}, {}
            for found in pool.map(block, tasks(job, name, requested)):
                for i, j, xyz, crop in found:
                    points[i, j] = xyz
                    crops[i, j] = crop
            ids = sorted((i, j) for i in requested for j in requested[i])
            if sorted(points) != ids:
                raise ValueError('Missing detections')
            with dest.open('xb') as f:
                np.savez(f, groups=json.dumps(groups), ids=ids,
                         points=np.concatenate([points[k] for k in ids]),
                         sizes=[len(points[k]) for k in ids],
                         crops=np.concatenate([crops[k].reshape(-1) for k in ids]),
                         shapes=[crops[k].shape for k in ids],
                         source=file_hash(job/'parts_raw'/(name+'.npz')))
            print(name, len(ids), 'recovered, s', round(perf_counter()-start, 2), flush=True)


def encode(out, weights, device, batch, audit=False):
    import torch
    from PIL import Image
    from full_roman_mapping import _encoder
    model, preprocess = _encoder(weights, device)
    stats = {}
    with torch.inference_mode():
        for name in ORDER:
            dest = out/(name+'-clip.npz')
            if not audit and dest.exists():
                continue
            src = out/(name+'.npz')
            start = perf_counter()
            with np.load(src) as f:
                shapes, data, ids = f['shapes'], f['crops'], f['ids']
            crops = np.split(data, np.cumsum(np.prod(shapes, axis=1))[:-1])
            if audit:
                # ViT-L/14 eval operates independently on each crop. At selected
                # exposure boundaries, remove every later crop in the GPU batch.
                with np.load(dest) as f:
                    codes = f['codes']
                    if (f['source'].item() != file_hash(src) or int(f['batch']) != batch
                            or f['device'].item() != device):
                        raise ValueError('Different inference inputs')
                cuts = np.flatnonzero(np.diff(ids[:,0]) > 0) + 1
                cuts = cuts[(cuts % batch > 0) & (cuts//batch < len(crops)//batch)]
                checks = []
                for stop in cuts[np.linspace(0,len(cuts)-1,3,dtype=int)]:
                    start = (stop//batch)*batch
                    tensors = [preprocess(Image.fromarray(arr.reshape(shape)))
                               for arr, shape in zip(crops[start:stop], shapes[start:stop])]
                    x = torch.zeros((batch,3,224,224))
                    x[:len(tensors)] = torch.stack(tensors)
                    prefix = model(x.to(device)).cpu().numpy()[:len(tensors)]
                    delta = np.max(np.abs(prefix-codes[start:stop]))
                    np.testing.assert_allclose(prefix, codes[start:stop], atol=1e-5, rtol=1e-6)
                    checks.append(dict(retained=len(tensors), absent=batch-len(tensors),
                                       max_abs=float(delta)))
                stats[name] = checks
                continue
            codes = []
            for j in range(0, len(crops), batch):
                tensors = [preprocess(Image.fromarray(arr.reshape(shape)))
                           for arr, shape in zip(crops[j:j+batch], shapes[j:j+batch])]
                codes.append(model(torch.stack(tensors).to(device)).cpu().numpy())
                if j == 0 or j % (batch*20) == 0:
                    print(name, j, '/', len(crops), round(perf_counter()-start, 2), flush=True)
            codes = np.concatenate(codes)
            if not np.isfinite(codes).all() or codes.shape != (len(crops), 768):
                raise ValueError('Bad CLIP crop descriptors')
            with dest.open('xb') as f:
                np.savez(f, codes=codes, source=file_hash(src), device=device, batch=batch)
            print(name, len(crops), 'encoded, s', round(perf_counter()-start, 2), flush=True)
    if audit:
        write(out/'clip-audit.json', stats)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--weights', type=Path)
    cli.add_argument('--workers', type=int, default=5)
    cli.add_argument('--device', choices=['mps', 'cpu'], default='mps')
    cli.add_argument('--batch', type=int, default=16)
    cli.add_argument('--audit', action='store_true', help='Check CLIP descriptor prefix consistency')
    args = cli.parse_args()
    if args.audit and not args.weights:
        cli.error('--audit requires --weights')
    if args.weights:
        encode(args.out, args.weights, args.device, args.batch, args.audit)
    else:
        extract(args.job, args.out, args.workers)

"""E26: controlled MIT ROMAN registration on E25 causal uprights. No labels.

Use clipperpy at full_roman.CLIPPER_REVISION, not the featureless build.
Write DINO shortlist responses first, then all pairs for matcher evaluation.
See graph_roman26_parts for the local measured shape and CLIP observations.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
import struct
from time import perf_counter

import numpy as np

from full_data import file_hash, write
import full_roman as roman
from graph_match25 import load_runs, bank, requests
from paired_prepare import ORDER


def semantic(codes):
    """Incremental unit-normalized mean, as in ROMAN Segment."""
    mean = np.zeros(768)
    for i, vector in enumerate(codes):
        mean = i*mean + vector/np.linalg.norm(vector)
        mean /= np.linalg.norm(mean)
    return mean


def encode(key, records, *, shape_only=False):
    """Count actual transport bytes: UTF-8 centre key, vertices, support IDs."""
    raw = key.encode()
    chunks = [struct.pack('<HH', len(raw), len(records)), raw]
    for features, support in records:
        v = np.asarray(features, '<f4')
        if v.shape != (7 if shape_only else 775,) or not np.isfinite(v).all() or not support:
            raise ValueError('Malformed ROMAN observation')
        chunks += [v.tobytes(), struct.pack('<H'+'H'*len(support), len(support), *support)]
    return b''.join(chunks)


def decode(payload, *, shape_only=False):
    n, m = struct.unpack_from('<HH', payload, 0)
    key, i = payload[4:4+n].decode(), 4+n
    objects, support = [], []
    for _ in range(m):
        v = np.frombuffer(payload, '<f4', 7 if shape_only else 775, i)
        objects.append(v if shape_only else dict(centre=v[:3], shape=v[3:7], embedding=v[7:]))
        i += v.nbytes
        length, = struct.unpack_from('<H', payload, i)
        support.append(struct.unpack_from('<'+'H'*length, payload, i+2))
        i += (length+1)*2
    if i != len(payload):
        raise ValueError('Unconsumed payload bytes')
    if shape_only:
        features = np.array(objects, dtype=float).reshape(-1,7)
        if not np.isfinite(features).all() or np.any(features[:,3:] <= 0):
            raise ValueError('Invalid shape record')
        return key, roman.Prepared(features, np.arange(m), {}), support
    return key, roman.prepare(objects), support


def transmit(job, out, frames, parts, windows, *, shape_only=False):
    sizes = {w:{} for w in windows}
    banks = {w:{} for w in windows}
    hashes = {w:sha256() for w in windows}
    for name in ORDER:
        src = out/(name+'.npz')
        with np.load(src) as data:
            if data['source'].item() != file_hash(job/'parts_raw'/(name+'.npz')):
                raise ValueError('Mismatched object bank')
            groups = json.loads(data['groups'].item())
            surfaces = np.split(data['points'], np.cumsum(data['sizes'])[:-1])
            ids = {tuple(pair):i for i, pair in enumerate(data['ids'])}
        if not shape_only:
            with np.load(out/(name+'-clip.npz')) as clip:
                if clip['source'].item() != file_hash(src):
                    raise ValueError('Mismatched crops')
                codes = clip['codes']
        cache = {}
        for key, snapshot in groups.items():
            for w in windows:
                part = parts[key][w]
                rows = []
                for group, node, support in zip(snapshot[w], part['nodes'], part['support'], strict=True):
                    if tuple(i for i, j in group) != support or max(support) > frames[key]['index']:
                        raise ValueError('Different or unreleased evidence')
                    valid = tuple(ids[tuple(pair)] for pair in group)
                    if valid not in cache:
                        attrs = roman.shape(np.concatenate([surfaces[i] for i in valid]))
                        descriptor = np.empty(0) if shape_only else semantic(codes[list(valid)])
                        cache[valid] = attrs, descriptor
                    attrs, descriptor = cache[valid]
                    if attrs is not None:
                        rows.append((np.r_[node[:3], attrs, descriptor], support))
                wire = encode(key, rows, shape_only=shape_only)
                label, vertices, sources = decode(wire, shape_only=shape_only)
                if label != key or sources != [s for _,s in rows]:
                    raise ValueError('Wire roundtrip failure')
                banks[w][key] = vertices, sources
                sizes[w][key] = len(wire)
                hashes[w].update(wire)
    for w in windows:
        if set(banks[w]) != set(frames):
            raise ValueError('Missing snapshots')
    return banks, sizes, {w:h.hexdigest() for w,h in hashes.items()}


def response(pair, data):
    (a, sa), (b, sb) = (data[k] for k in pair)
    T, pairs = roman.solve(a,b)
    fit = None if T is None else dict(
        T=T, count=len(pairs),
        support=[sorted({k for u in ids for k in sources[u]})
                 for ids, sources in zip(pairs.T, (sa,sb))])
    return dict(keys=list(pair), roman=fit)


def _init_worker(data):
    global _data
    _data = data


def _respond(pair):
    return response(pair, _data)


def _fit(pair):
    a,b = pair
    T, hits = roman.solve(_data[a][0], _data[b][0])
    return T, len(hits)


def exhaustive(pool, pairs, out):
    """Ordered parallel throughput, not the serial latency benchmark."""
    count = np.zeros(len(pairs), dtype=int)
    T = np.full((len(pairs),4,4), np.nan)
    start = perf_counter()
    for i,(pose, n) in enumerate(pool.map(_fit, pairs, chunksize=16)):
        if pose is not None:
            T[i] = pose
            count[i] = n
        if i and i % 20000 == 0:
            print(out.name, i, round(perf_counter()-start, 2), 's', flush=True)
    total = perf_counter()-start
    with out.open('xb') as f:
        np.savez(f, keys=np.asarray(pairs), count=count, T=T)
    print(out.name, int(np.count_nonzero(count)), 'poses, s', round(total, 2), flush=True)
    return dict(sha256=file_hash(out), calls=len(pairs), seconds=total)


def timing(data, pairs):
    vertices = {k:p[0] for k,p in data.items()}
    ids = np.random.default_rng(26).choice(len(pairs),1000,replace=False)
    for i in ids[:50]:
        a,b = pairs[i]
        roman.solve(vertices[a], vertices[b])
    times = []
    for i in ids:
        a,b = pairs[i]
        start = perf_counter()
        roman.solve(vertices[a], vertices[b])
        times.append(1000*(perf_counter()-start))
    return dict(calls=len(times), mean_ms=np.mean(times),
                median_ms=np.median(times), p95_ms=np.percentile(times,95))


def run(job, out, workers, time_only=False, shape_only=False):
    import clipperpy
    start = perf_counter()
    runs, frames = load_runs(job, raw=True, received=True)
    parts = bank(job, True, frames)
    pairs = [p for a,b in combinations(ORDER,2)
             for p in product(runs[a]['ids'],runs[b]['ids'])]
    windows = ('wide',) if shape_only else ('wide','near')
    banks, sizes, digests = transmit(job, out, frames, parts, windows, shape_only=shape_only)
    if time_only:
        for w in windows:
            if digests[w] != json.loads((out/'manifest.json').read_bytes())['windows'][w]['wire']:
                raise ValueError('Rebuilt packets do not match')
        write(out/'timing.json', {w:timing(banks[w],pairs) for w in windows})
        return
    shortlist = list(requests(job, frames, received=True))
    report = dict(prepare_seconds=perf_counter()-start, workers=workers,
                  solver_sha256=file_hash(Path(clipperpy.__file__)),
                  blind_sha256=file_hash(job/'received'/'blind.json'), windows={})
    for w in windows:
        prefix = 'shape-' if shape_only else ('' if w == 'wide' else 'near-')
        path = out/(prefix+'rows.json')
        write(out/(prefix+'wire.json'), sizes[w])
        with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                                 initargs=(banks[w],)) as pool:
            rows = list(pool.map(_respond, shortlist, chunksize=8))
            write(path, rows)
            report['windows'][w] = dict(
                wire=digests[w], responses=file_hash(path),
                vertices=sum(len(x[1]) for x in banks[w].values()),
                original=sum(len(part[w]['nodes']) for part in parts.values()),
                bytes_per_recipient=sum(sizes[w].values()))
            print(path.name, sum(bool(row['roman']) for row in rows), 'fits, s',
                  round(perf_counter()-start,2), flush=True)
            if not shape_only:
                path = out/('all.npz' if w == 'wide' else 'near.npz')
                report['windows'][w]['all'] = exhaustive(pool, pairs, path)
    write(out/('shape-manifest.json' if shape_only else 'manifest.json'), report)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--workers', type=int, default=8)
    group = cli.add_mutually_exclusive_group()
    group.add_argument('--time-only', action='store_true')
    group.add_argument('--shape-only', action='store_true')
    run(**vars(cli.parse_args()))

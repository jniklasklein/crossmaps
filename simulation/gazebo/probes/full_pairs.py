"""E17 blind all-pairs registration. Neither mode reads reference labels.

Use the E16 clipperpy build for layout and the v0.1.3 submodule build for
semantic. Archives are per source run, before any per-pair reply charge.
"""
import argparse
from hashlib import sha256
from itertools import combinations, product
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np

import full_roman
import paired_objects
from paired_prepare import ORDER


METHODS = {'layout': ('layout', 'pre_gate') + paired_objects.METHODS,
           'semantic': full_roman.METHODS}


def semantic_archive(records, keys):
    """Round-trip both sides through identical float32 fields before solving."""
    if set(records) != set(keys):
        raise ValueError('Landmark bank does not cover exactly the sensor centres')
    bank, sent = {}, 0
    for key in keys:
        # uint32 key length, UTF-8 bytes, uint32 row count. The embedding
        # dimension is fixed for the entire experiment, not sent per row.
        sent += 8 + len(key.encode('utf-8'))
        rows = []
        for obj in records[key]:
            row = {field: np.asarray(obj[field], dtype='<f4')
                   for field in ('centre', 'shape', 'embedding')}
            sent += sum(v.nbytes for v in row.values())
            rows.append(row)
        bank[key] = full_roman.prepare(rows)
    return bank, sent


def read_banks(root, mode):
    runs, banks, inputs, archives = [], {}, {}, {}
    dimensions = set()
    for name in ORDER:
        folder = root / name
        if not folder.exists():
            continue
        if mode == 'layout':
            data = paired_objects.read_run(root, name)
            bank, sent = paired_objects.transmit(data)
        else:
            data = json.loads((folder / 'index.json').read_bytes())
            payload = (folder / 'landmarks.json').read_bytes()
            manifest = folder / 'features.json'
            if manifest.exists() and sha256(payload).hexdigest() != json.loads(manifest.read_bytes())['maps']:
                raise ValueError(f'Landmark bank differs from sensor feature manifest: {name}')
            records = json.loads(payload)
            del payload
            bank, sent = semantic_archive(records, [c['key'] for c in data['centres']])
            del records
            dimensions.update(o.features.shape[1] for o in bank.values() if len(o.features))
        keys = [c['key'] for c in data['centres']]
        if (data['name'] != name or not keys or len(set(keys)) != len(keys)
                or set(keys).intersection(banks) or len(dimensions) > 1):
            raise ValueError(f'Inconsistent run, centre keys or embedding dimensions: {name}')
        inputs[name], archives[name] = data['sha256'], sent
        banks.update(bank)
        runs.append(keys)
    if len(runs) < 2:
        raise ValueError('At least two sensor runs required')
    return runs, banks, inputs, archives


def _init_worker(banks, mode):
    # Send the bank once per process, not once per pair.
    global _banks, _mode
    _banks, _mode = banks, mode


def _pair(job):
    i, (a, b) = job
    target, source = _banks[a], _banks[b]
    if _mode == 'layout':
        fits, _ = paired_objects.register(target, source)
        return i, [(fits[m]['T'], fits[m]['n']) for m in METHODS[_mode]]
    results = []
    for method in METHODS[_mode]:
        pose, pairs = full_roman.solve(target, source, method)
        results.append((pose, len(pairs)))
    return i, results


def _jobs(runs):
    for first, second in combinations(runs, 2):
        yield from product(first, second)


def compare(root, out, mode, workers=1):
    if out.exists() or out.suffix != '.npz' or workers < 1:
        raise ValueError('Use fresh .npz output and a positive worker count')
    start = time.monotonic()
    runs, banks, inputs, archives = read_banks(root, mode)
    count = sum(len(a)*len(b) for a, b in combinations(runs, 2))
    print(mode, count, 'pairs across', len(runs), 'runs;', workers, 'workers', flush=True)
    # Keep one dense array per output, not hundreds of thousands of Python
    # result dictionaries. Worker completion order does not affect row order.
    keys = np.empty((count, 2), dtype=f'<U{max(map(len, banks))}')
    result = dict(keys=keys, inputs=json.dumps(inputs), archives=json.dumps(archives))
    for method in METHODS[mode]:
        result[method] = np.full((count, 4, 4), np.nan)
        result[method+'_n'] = np.zeros(count, dtype=np.int32)

    def consume(stream):
        for done, (i, fits) in enumerate(stream, 1):
            for name, (transform, n) in zip(METHODS[mode], fits):
                if transform is not None:
                    result[name][i] = transform
                result[name+'_n'][i] = n
            if done % 5000 == 0 or done == count:
                print(mode, done, '/', count, f'{time.monotonic()-start:.1f}s', flush=True)

    for i, pair in enumerate(_jobs(runs)):
        keys[i] = pair
    jobs = enumerate(_jobs(runs))
    if workers == 1:
        _init_worker(banks, mode)
        consume(map(_pair, jobs))
    else:
        with mp.get_context('spawn').Pool(workers, initializer=_init_worker,
                                          initargs=(banks, mode)) as pool:
            consume(pool.imap_unordered(_pair, jobs, chunksize=16))
    with out.open('xb') as f:
        np.savez_compressed(f, **result)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--mode', choices=METHODS, required=True)
    parser.add_argument('--workers', type=int, default=1)
    compare(**vars(parser.parse_args()))

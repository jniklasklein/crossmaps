"""E26. Run the E25 matcher on every canonical pair. Does not read labels.

Exhaustive matrix is for *offline matcher comparison* only. Snapshot data
are causal but this column set cannot be used to select streaming requests.
"""
import argparse
from itertools import combinations, product
from pathlib import Path
import time

import cv2
import numpy as np

from full_data import file_hash, write
from graph_match25 import bank, fit_pairs, load_runs
from paired_prepare import ORDER


FAMILIES = ('texture', 'local', 'graph')


def pairs_of(runs):
    return [p for a, b in combinations(ORDER, 2)
            for p in product(runs[a]['ids'], runs[b]['ids'])]


def hashes(job):
    return {f: file_hash(job/f) for f in ['edges.dylib'] + [
        'parts_raw/'+n+'.npz' for n in ORDER]}


def run(job, out, workers):
    if workers < 1:
        raise ValueError('positive worker count required')
    cv2.setNumThreads(1)
    runs, frames = load_runs(job, raw=True, received=True)
    data = bank(job, True, frames)
    pairs = pairs_of(runs)
    inputs = hashes(job)
    out.mkdir(exist_ok=True, parents=True)
    n = len(pairs)
    count = {f: np.zeros(n, np.int32) for f in FAMILIES}
    T = {f: np.full((n, 4, 4), np.nan) for f in FAMILIES}
    elapsed = 0.
    for i in range(0, n, 2048):
        batch = pairs[i:i+2048]
        start = time.perf_counter()
        rows = fit_pairs(data, batch, job/'edges.dylib', workers)
        elapsed += time.perf_counter() - start
        if [tuple(r['keys']) for r in rows] != batch:
            raise ValueError('pair order changed')
        for index, row in enumerate(rows, i):
            for f in FAMILIES:
                if row[f]:
                    count[f][index] = row[f]['count']
                    T[f][index] = row[f]['T']
        print(i+len(rows), n, round(elapsed, 2), flush=True)
    if hashes(job) != inputs:
        raise ValueError('inputs changed')
    outputs = {}
    for family in FAMILIES:
        f = out/(family+'.npz')
        with f.open('xb') as handle:
            np.savez_compressed(handle, keys=np.asarray(pairs),
                                count=count[family], T=T[family])
        outputs[family] = file_hash(f)
    write(out/'predictions.json', dict(inputs=inputs, outputs=outputs, pairs=n,
                                       workers=workers, fit_seconds=elapsed))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--workers', type=int, default=4)
    run(**vars(cli.parse_args()))

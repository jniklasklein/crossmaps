"""E20: exact, drive-wide reciprocal appearance edges, before choosing submaps."""
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path
import argparse

import numpy as np

from full_data import file_hash
from paired_prepare import ORDER
from scene_witness import _load


def reciprocal(x, y, tile=3072):
    """Tiled exact RootSIFT search. Both maxima use the same dot products."""
    left = np.full(len(x), -np.inf, np.float32)
    right = np.full(len(y), -np.inf, np.float32)
    idx = np.zeros(len(x), np.int32)
    for i in range(0, len(x), tile):
        a = slice(i, i+tile)
        for j in range(0, len(y), tile):
            b = slice(j, j+tile)
            m = x[a] @ y[b].T
            k = m.argmax(axis=1)
            v = m[np.arange(len(k)), k]
            take = v > left[a]
            idx[a][take] = j + k[take]
            np.maximum(left[a], v, out=left[a])
            np.maximum(right[b], m.max(axis=0), out=right[b])
    if not len(y):
        return np.empty((0, 3))
    ids = np.flatnonzero((left >= .90) & (left == right[idx]))
    # Break duplicate descriptor ties in original feature order.
    return np.column_stack((ids, idx[ids], left[ids]))[np.sort(
        np.unique(idx[ids], return_index=True)[1])]


def extract(job, anchors, out):
    raw = _load(job, anchors)
    roots = {}
    for name in ORDER:
        d = raw[name+'_desc'].astype(np.float32)
        roots[name] = np.sqrt(d / np.maximum(1., d.sum(axis=1, keepdims=True)))

    def search(pair):
        a,b = pair
        rows = reciprocal(roots[a], roots[b])
        print(a,b,len(rows),flush=True)
        return a+'-'+b, rows

    with ThreadPoolExecutor(max_workers=4) as pool:
        result = dict(pool.map(search, combinations(ORDER,2)))
    with out.open('xb') as f:
        np.savez_compressed(f, anchors=file_hash(anchors), **result)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','anchors','out'):
        p.add_argument(key, type=Path)
    extract(**vars(p.parse_args()))

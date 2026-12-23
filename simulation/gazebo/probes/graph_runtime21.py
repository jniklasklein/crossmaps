"""E21 · Wall-clock E20 registration from local (not cross-robot) caches.

Use identical frozen proposal rules. Batch times the original drive-wide
implementation. The single-request variant computes the same matches lazily:
any global reciprocal pair must first be reciprocal within its local windows.
No ground truth pose file is opened here.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import os
from pathlib import Path
import platform
from time import perf_counter

import cv2
import numpy as np

from full_data import file_hash, write
from full_rescue import Bank
import graph_corners20
import graph_proposal19
import graph_reverse20
from graph_blind20 import read_predictions, variants
from graph_rules19 import models, quality, rigid, transform
from scene_witness import _load


DIGESTS = {
    'pairs.json': '5e0b7b2b513841cb67aa5fc88c790f3c97a9bb7afa5ef2ced91abe367043e857',
    'anchors.npz': '41ce28f31d2fe51fff8138d79a9d4a0ce93d01b3635233bb9d5719e7557c3ed2',
    'flat.npz': '0c7103b426b6a3570a93d0b17ce53f7295890df2422c4d52333692972f6cb9c7',
    'corners.npz': '1115d3a0c06720dfc1fda22621aa187bca2fb3ee5557691ed3024db2f97059f2',
    'near.npz': '15e5ad95d04e16c607e077682738f92d4c0f3646a65008e9da43f5126b76c01e',
    'street.npz': 'fa7f04a9120172420866632ff2760e720660cf2c5c8f85d3e72e8a017dd7116d',
}
THREADS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
           'OMP_NUM_THREADS')
SEED = 20261216


def verify(path):
    if file_hash(path) != DIGESTS[path.name]:
        raise ValueError(f'Changed E20 input or result: {path.name}')


def layout(a, b, row):
    """E19 flat rigid-margin rule as used by graph_cycle20._pool."""
    if not quality(row) or row[10] > .18 or row[6] - row[7] <= 1:
        return None
    ids = row[11:].astype(int)
    i = np.flatnonzero(ids >= 0)
    j = ids[i]
    if len(i) != row[5] or len(np.unique(j)) != len(j):
        raise ValueError('Invalid graph assignment')
    if rigid(a[i, :2], b[j, :2]):
        return transform(row)
    return None


def combine(job, folder):
    bank = Bank(job)
    graphs, _ = graph_proposal19.local_graphs(bank, job, 30)
    nodes = dict(zip(bank.centres, graphs))
    winner = {}
    for idx, row in models(folder, bank, 'flat')[0].items():
        a, b = bank.keys[idx]
        pose = layout(nodes[a], nodes[b], row)
        if pose is not None:
            winner[idx] = ('layout', pose)
    for name, radius in (('street', 30), ('near', 15)):
        rows = read_predictions(folder/(name+'.npz'), bank, radius, folder/'corners.npz')
        for idx, record in variants(rows)['adaptive'].items():
            winner[idx] = (name, record[0])
    return len(bank.keys), winner


def batch(job, anchors, lib, folder):
    folder.mkdir()
    t0 = perf_counter()
    graph_corners20.extract(job, anchors, folder/'corners.npz')
    t1 = perf_counter()
    graph_reverse20.predict(job, anchors, folder/'corners.npz', folder/'near.npz', 15)
    t2 = perf_counter()
    graph_reverse20.predict(job, anchors, folder/'corners.npz', folder/'street.npz', 30)
    t3 = perf_counter()
    graph_proposal19.predict(job, lib, folder/'flat.npz', 30, False)
    t4 = perf_counter()
    count, winner = combine(job, folder)
    t5 = perf_counter()
    for name in ('corners.npz', 'near.npz', 'street.npz', 'flat.npz'):
        verify(folder/name)
    if count != 147834 or len(winner) != 661:
        raise ValueError('Unexpected E20 count')
    report = dict(pairs=count, responses=Counter(x[0] for x in winner.values()),
                  seconds=dict(corners=t1-t0, near=t2-t1, street=t3-t2, flat=t4-t3,
                               selection=t5-t4, total=t5-t0),
                  amortized_ms=(t5-t0)*1000/count)
    print(report, flush=True)
    write(folder/'batch.json', report)
    return report


def init(anchors):
    cv2.setNumThreads(1)
    if any(os.getenv(k) != '1' for k in THREADS):
        raise ValueError('Expected single-threaded BLAS/OpenMP')
    verify(anchors)

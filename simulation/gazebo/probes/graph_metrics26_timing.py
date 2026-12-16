"""Paired CPU timing sample of matcher only. No labels or anchor selection."""
import argparse
import hashlib
from pathlib import Path
import platform
import time

import cv2
import numpy as np

from full_data import write
from graph_match25 import bank, landmark, load_runs, texture
from graph_metrics26_bank import hashes, pairs_of
from graph_proposal19 import align


def timer(job, out, n=1000, seed=26):
    runs, frames = load_runs(job, raw=True, received=True)
    cv2.setNumThreads(1)
    data = bank(job, True, frames)
    pairs = pairs_of(runs)
    indices = np.random.default_rng(seed).choice(len(pairs), n, replace=False)

    def test(index):
        a, b = [data[k] for k in pairs[index]]
        start = time.perf_counter_ns()
        tx = texture(a['near'], b['near'])
        t1 = time.perf_counter_ns()
        near = landmark(a['near'], b['near'], True, None)
        t2 = time.perf_counter_ns()
        row, = align(job/'edges.dylib', [a['wide']['nodes'], b['wide']['nodes']],
                     [(0, 1)], False)
        wide = landmark(a['wide'], b['wide'], False, row)
        t3 = time.perf_counter_ns()
        return [t1-start, t2-t1, t3-t2, t3-start], [bool(tx), bool(near), bool(wide)]

    for i in indices[:50]:
        test(i)
    times, fits = zip(*(test(i) for i in indices))
    metric = {}
    for family, ms in zip(['texture', 'local', 'graph', 'all'], np.array(times).T/1e6):
        metric[family] = dict(mean=ms.mean(), p50=np.median(ms), p95=np.percentile(ms, 95))
    result = dict(inputs=hashes(job), sample=n, warmup=min(50, n), seed=seed,
                  sample_hash=hashlib.sha256(indices.astype('<i8').tobytes()).hexdigest(),
                  proposals=np.sum(fits, axis=0).tolist(), ms=metric,
                  system=[platform.system(), platform.release(), platform.machine()],
                  versions=[platform.python_version(), np.__version__, cv2.__version__])
    write(out, result)
    print(metric)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('out', type=Path)
    timer(**vars(cli.parse_args()))

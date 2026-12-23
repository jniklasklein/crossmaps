"""Replay a retained two-rover capture order over a shared link; no truth inputs.

The resulting check receipts can be joined with E0 by the offline scorer.
Do not treat a delivered RGB-D pair as verified, confirmed or localized.
"""
import argparse
import json
from pathlib import Path

from alignment_pairs import APP, load_cutoff, sha
from collab_retrieval_exchange import replay_exchange


TRACES = ((0, ()), (1_000_000, ()), (100_000, ()), (1_000_000, ((30., 60.),)))
DEFAULT_MODES = ('global', 'segments', 'objects', 'graph')


def _code():
    files = [Path(__file__), Path(__file__).with_name('alignment_pairs.py'),
             APP/'collab_retrieval_exchange.py', APP/'collab_object_retrieval.py']
    return {f.name: sha(f) for f in files}


def bench(run, evidence, out, budgets, modes=DEFAULT_MODES, flow=False):
    if out.exists():
        raise FileExistsError(out)
    code = _code()
    frames, _, identity = load_cutoff(run, evidence)
    deadline_s = frames[-1]['arrival_s'] + 10.
    results = []
    for budget in budgets:
        for mode in modes:
            conditions = [('fifo',bps,outages,None) for bps,outages in TRACES]
            if flow and budget == 2:
                conditions += [(p,bps,(),limit) for p in ('fifo','window','reciprocal')
                               for bps,limit in ((100_000,5_000_000),(100_000,None),(1_000_000,None))
                               if p!='fifo' or limit is not None]
            for admission,bps,outages,limit in conditions:
                arm = replay_exchange(frames, mode, budget=budget, bps=bps,
                                      outages=outages, deadline_s=deadline_s,
                                      admission=admission,byte_cap=limit)
                results.append(arm)
                print(run.name, mode, admission, budget, bps, outages, arm['wire_bytes'], 'bytes',
                      len(arm['checks']), 'checks', flush=True)
    if code != _code():
        raise ValueError('Replay code changed while benchmarking; rerun.')
    with out.open('x') as stream:
        json.dump(dict(identity=identity, code=code, results=results), stream,
                  allow_nan=False, separators=(',', ':'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('evidence', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--budgets', nargs='+', type=int, default=[2])
    parser.add_argument('--flow',action='store_true',help='Also test one outstanding request and reverse matching at budget 2')
    parser.add_argument('--modes', nargs='+', choices=(*DEFAULT_MODES, 'compact'),
                        default=DEFAULT_MODES)
    bench(**vars(parser.parse_args()))

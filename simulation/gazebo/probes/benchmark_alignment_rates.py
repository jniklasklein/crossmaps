"""Exploratory paired rate sensitivity, not new trials or two-way consensus.

An eligible query has a correct, verifiable earlier peer frame in the frozen
grid. Credit at most one timely hit per query, even if both checks pass.
Times are seconds since the first retained capture arrived, not CPU timings.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2

from benchmark_alignment import (APP, elapsed, ground_truth, judge_radio, load_cutoff,
                                 load_grid, opportunities, sha)
from benchmark_alignment_exchange import _code
from benchmark_alignment_peer import first_promotions
from collab_retrieval_exchange import replay_exchange


RATES = (80_000, 90_000, 100_000, 110_000, 120_000)
MODES = ('global', 'compact')


def _digests():
    files = [Path(__file__), Path(__file__).with_name('benchmark_alignment.py'),
             Path(__file__).with_name('benchmark_alignment_peer.py'),
             APP/'collab_backend.py', APP/'collab_alignment_policy.py', APP/'collab_evaluation.py']
    return {**_code(), **{p.name: sha(p) for p in files}}


def evaluate(run, evidence, pairs, out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    code = _digests()
    frames, cfg, identity = load_cutoff(run, evidence)
    grid = load_grid(pairs, identity, frames)
    config = dict(budget=2, admission='reciprocal', byte_cap=5_000_000,
                  deadline_s=frames[-1]['arrival_s'] + 10.)
    arms, events = [], []
    for bps in RATES:
        for mode in MODES:
            arm = replay_exchange(frames, mode, bps=bps, **config)
            arms.append(arm)
            events.append(first_promotions(arm, frames, cfg, grid))

    # Freeze all simulated checks and local promotion decisions before scoring.
    # Reuse the main judge's cohort, budget, wire, and deadline invariants.
    with TemporaryDirectory() as tmp:
        trace = Path(tmp)/'radio.json'
        with trace.open('x') as stream:
            json.dump(dict(identity=identity, code=_code(), results=arms), stream,
                      allow_nan=False, separators=(',', ':'))
        truth = ground_truth(run, frames, identity)
        positive, cohort = opportunities(frames, grid, truth)
        report = judge_radio(trace, identity, grid, positive)
        report['radio_sha'] = sha(trace)
    report.update(run=run.name, cutoff=identity['cutoff'], code=code, checks_sha=sha(pairs),
                  truth_sha=sha(run/'probe-keyframe-truth.json'), identity=identity, cohort=cohort,
                  config=dict(**config, rates_bps=RATES, modes=MODES))
    for row, event in zip(report['results'], events):
        row['eligible_queries'] = len(positive)
        row['timely_hit_rate'] = row['hit_queries']/len(positive) if positive else None
        row['first_local'] = {
            peer: dict(time_s=elapsed(t), loops=len(active),
                       correct=sum(b in positive.get(a, ()) for a, b in active))
            for peer, (t, active) in event.items()
        }
        print(run.name, row['bps'], row['mode'], row['hit_queries'], '/', len(positive),
              row['first_local'])
    if code != _digests():
        raise ValueError('Replay code changed while benchmarking; rerun.')
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run', 'evidence', 'pairs', 'out'):
        parser.add_argument(name, type=Path)
    evaluate(**vars(parser.parse_args()))

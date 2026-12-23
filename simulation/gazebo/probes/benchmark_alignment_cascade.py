"""Replay both endpoints of benchmark_alignment_growth with a bounded reranker.

Supply OUT --drive RUN EVIDENCE PAIRS [--drive ...]. Times include the vector
scan in all arms but exclude index construction, transmission and verification.
Byte counts are serialized peer summaries at query time, not measured network
traffic or heap size. Both rerankers materialize both summaries for every
frame. Dual nomination replaces eight image slots with independent object
nominations, backfilling to the same limit.
"""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np

from alignment_pairs import APP, load_cutoff, sha
from benchmark_alignment import ground_truth, hits, load_grid, opportunities
from benchmark_alignment_growth import descriptor, key, negatives, pack, rebind
from collab_backend import Backend
from collab_dual_shortlist import DualShortlist
from collab_shortlist import Shortlist

LIMIT = 16


def rank(packets, extra):
    targets = {p['robot']: p for p in packets}
    own = {r: Shortlist() for r in targets}
    peers = {r: Shortlist() for r in targets}
    dual_own = {r: DualShortlist() for r in targets}
    dual_peers = {r: DualShortlist() for r in targets}
    sizes = {r: [0, 0, 0] for r in targets}

    def append(robot, p, prior=False):
        image = p['global_wire']
        graph = rebind(p['graph'], targets[robot]) if prior else p['graph']
        peers[robot].add_encoded(image, graph)
        dual_peers[robot].add_encoded(image, graph)
        count, g, combined = sizes[robot]
        sizes[robot] = [count+1, g+len(image), combined+len(image)+len(graph)]

    for robot in targets:
        for p in extra:
            append(robot, p, prior=True)
    visible = []
    ranks = {'global': {}, 'cascade': {}, 'dual': {}}
    ms = {mode: [] for mode in ranks}
    for i, p in enumerate(packets):
        robot, q = p['robot'], p['id']
        other, = (r for r in peers if r != robot)
        left, right = own[robot], peers[other]
        left.add_encoded(p['global_wire'], p['graph'])
        dual_own[robot].add_encoded(p['global_wire'], p['graph'])
        visible.append(sizes[other])
        # Counterbalance which search runs first; each does its own scan.
        modes = ['global', 'cascade'] if i % 2 else ['cascade', 'global']
        modes.insert(i % 3, 'dual')
        for mode in modes:
            start = perf_counter_ns()
            if mode == 'dual':
                ranked = dual_own[robot].rank(q, dual_peers[other], limit=LIMIT)
            elif mode == 'global':
                ranked = left.rank_global(q, right)
            else:
                ranked = left.rank(q, right, limit=LIMIT)
            ms[mode].append((perf_counter_ns()-start)/1e6)
            ranks[mode][q] = [k for k, _ in ranked]
        image, cascade = ranks['global'][q], ranks['cascade'][q]
        if len(image) != sizes[other][0] or sorted(image[:LIMIT]) != sorted(cascade):
            raise ValueError('Candidate count or shortlist mismatch')
        dual = ranks['dual'][q]
        if (len(dual) != len(cascade) or len(set(dual)) != len(dual)
                or not set(image[:LIMIT//2]).issubset(dual) or not set(dual).issubset(image)):
            raise ValueError('Dual shortlist mismatch')
        append(robot, p)
    return dict(n=len(extra), ranks=ranks, ms=ms, visible=visible)


def score(result, positive):
    counts, image_bytes, combined_bytes = zip(*result['visible'])
    ranks = result['ranks']

    def successes(rows, k):
        return {q for q, valid in positive.items() if valid.intersection(rows[q][:k])}

    ref = successes(ranks['global'], 2)
    arms = {}
    for mode, size in (('global', image_bytes), ('cascade', combined_bytes), ('dual', combined_bytes)):
        rows = ranks[mode]
        found = successes(rows, 2)
        arms[mode] = dict(hits=hits(rows, positive), gained_vs_global_at_2=len(found-ref),
                          lost_vs_global_at_2=len(ref-found), median_peer_bytes=np.median(size).item(),
                          max_peer_bytes=max(size), ms_p50_p95=np.percentile(
                              result['ms'][mode], [50, 95]).round(4).tolist())
    image = successes(ranks['global'], LIMIT)
    dual = successes(ranks['dual'], LIMIT)
    return dict(n=result['n'], median_candidates=np.median(counts).item(), arms=arms,
                shortlist_ceiling=len(image), dual_ceiling=len(dual),
                dual_gained=len(dual-image), dual_lost=len(image-dual),
                dual_recovered_at_2=len(successes(ranks['dual'], 2)-image))


def evaluate(drives, sim, out):
    cv2.setNumThreads(1)
    backend = Backend()
    paths = [Path(__file__)] + [Path(__file__).with_name(p) for p in
                                 ('benchmark_alignment_growth.py', 'benchmark_alignment.py', 'alignment_pairs.py')]
    paths.extend(APP/p for p in ('collab_backend.py', 'collab_object_retrieval.py',
                                 'collab_retrieval_exchange.py', 'collab_shortlist.py',
                                 'collab_dual_shortlist.py'))
    code = {p.name: sha(p) for p in paths}
    occupied = set(), set(), set()
    prepared = []
    space = None
    for run, evidence, _ in drives:
        frames, _, identity = load_cutoff(run, evidence)
        if space is None:
            space = frames[0]['feature_space_id']
        for f in frames:
            occupied[0].add(key(f))
            occupied[1].add(descriptor(f, space))
            occupied[2].add(f['id'])
        prepared.append(([pack(backend, f) for f in frames], identity))
        del frames

    pool, inventory, hashes = negatives(backend, sim, space, occupied)
    report = dict(code=code, inventory=inventory, feature_space=space, inputs=hashes,
                  unique=len(pool), limit=LIMIT, runs=[])
    # Freeze all rankings before reading any scoring labels.
    trials = [[rank(packets, extra) for extra in ([], pool)] for packets, _ in prepared]
    for (run, evidence, pairs), (_, identity), results in zip(drives, prepared, trials):
        frames, _, check = load_cutoff(run, evidence)
        if check != identity:
            raise ValueError('Changed input')
        positive, counts = opportunities(frames, load_grid(pairs, identity, frames),
                                         ground_truth(run, frames, identity))
        report['runs'].append(dict(run=run.name, cutoff=identity['cutoff'], grid_sha=sha(pairs),
                                   opportunities=counts, results=[score(r, positive) for r in results]))
    if code != {p.name: sha(p) for p in paths}:
        raise ValueError('Changed source')
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
    print(json.dumps(report['runs'], indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--drive', nargs=3, action='append', type=Path, required=True)
    parser.add_argument('--sim', type=Path, default=Path(__file__).resolve().parents[1]/'.runtime')
    args = parser.parse_args()
    evaluate(args.drive, args.sim, args.out)

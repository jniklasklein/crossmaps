"""Causal retrieval-only stress test. Perturb CMO1 summaries, never images or labels.

Run: python benchmark_alignment_tracks.py OUTPUT --drive RUN EVIDENCE PAIR_GRID
Repeat --drive for additional cutoffs. All faults occur *after* the 24-patch cap:
losing a patch cannot promote a lower-ranked mask. No change to the verifier.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import random

import numpy as np

from alignment_pairs import APP, load_cutoff, sha
from benchmark_alignment import ground_truth, hits, load_grid, opportunities
from collab_object_retrieval import HEADER, MODES, ObjectIndex


SEEDS = (11, 23, 47)


def conditions():
    yield 'clean', None
    yield 'split', None
    yield 'merge', None
    for seed in SEEDS:
        yield 'drop', seed
        yield 'drop_split', seed


class Faults:
    """Local faults only. Alias one nearest unpaired pair per view, from now on.

    This is a stressor, not a simulator of measured object errors; two local IDs
    may already refer to parts of the same object. Split is the no-memory arm:
    every new frame gets new IDs, but within-view grouping stays intact.
    """
    def __init__(self, mode, seed):
        self.mode = mode
        self.rng = random.Random(seed)
        self.aliases = defaultdict(dict)
        self.counts = Counter()

    def merge(self, rows, session):
        aliases = self.aliases[session]
        # Use the first (highest quality) patch as the track representative.
        centers = {}
        for track, _, mm, _, _ in rows:
            if track not in aliases:
                centers.setdefault(track, mm)
        if len(centers) >= 2:
            xyz = np.asarray(list(centers.values()), dtype=float)
            i, j = np.triu_indices(len(xyz), 1)
            pos = np.argmin(np.sum((xyz[i] - xyz[j]) ** 2, axis=1))
            a, b = list(centers)[i[pos]], list(centers)[j[pos]]
            aliases[a] = aliases[b] = a
            self.counts['pairs_aliased'] += 1
        for row in rows:
            new = aliases.get(row[0], row[0])
            self.counts['patches_relabelled'] += int(new != row[0])
            row[0] = new

    def apply(self, wire):
        magic, size = HEADER.unpack_from(wire)
        if magic != b'CMO1':
            raise ValueError('Stress test needs CMO1 observations')
        offset = HEADER.size + size
        robot, session, frame, space, rows = json.loads(wire[HEADER.size:offset])
        self.counts['patches'] += len(rows)
        if self.mode == 'clean':
            return wire
        if self.mode == 'merge':
            self.merge(rows, session)
        kept, vectors = [], bytearray()
        for row in rows:
            end = offset + row[3] + row[4]
            if self.mode.startswith('drop') and self.rng.randrange(3) == 0:
                self.counts['dropped'] += 1
            else:
                if self.mode.endswith('split'):
                    row[0] += ':' + frame
                kept.append(row)
                vectors.extend(wire[offset:end])
            offset = end
        header = json.dumps([robot, session, frame, space, kept], separators=(',', ':')).encode()
        return HEADER.pack(magic, len(header)) + header + vectors


def summarize(frames):
    # Independent packets: no ranking can consult tracks from the future.
    packets = []
    for f in frames:
        index = ObjectIndex()
        index.add(f)
        packets.append((f['robot_id'], index.encode(f['id'])))
    return packets


def rank(packets, faults):
    banks = {robot: ObjectIndex() for robot, _ in packets}
    ranks = {mode: {} for mode in MODES}
    for robot, payload in packets:
        own = banks[robot]
        peer, = (bank for key, bank in banks.items() if key != robot)
        q = own.add_encoded(faults.apply(payload))
        for mode in MODES:
            ranks[mode][q] = [fid for fid, score in own.rank(q, peer, mode)]
    return ranks


def score(ranks, clean, positive):
    def success(run):
        return {q for q, targets in positive.items() if targets.intersection(run[q][:2])}
    base, now = success(clean), success(ranks)
    return dict(hits_at_k=hits(ranks, positive), gained_at_2=len(now-base),
                lost_at_2=len(base-now), changed_top1=sum(r[:1] != clean[q][:1] for q, r in ranks.items()))


def trial(run, evidence, pairs):
    frames, _, identity = load_cutoff(run, evidence)
    packets = summarize(frames)
    results = {}
    for mode, seed in conditions():
        faults = Faults(mode, seed)
        ranks = rank(packets, faults)
        if mode.endswith('split') or mode == 'merge':
            ref = 'clean' if seed is None else f'drop_{seed}'
            if ranks['segments'] != results[ref][1]['segments']:
                raise ValueError('ID-only change unexpectedly altered patch ranking')
        label = mode if seed is None else f'{mode}_{seed}'
        results[label] = faults.counts, ranks
    # Only the judge opens the frozen verification grid and labels.
    positive, counts = opportunities(frames, load_grid(pairs, identity, frames),
                                     ground_truth(run, frames, identity))
    clean = results['clean'][1]
    arms = {label: dict(counts=counts_arm, **{m:score(ranks[m], clean[m], positive) for m in MODES})
            for label, (counts_arm, ranks) in results.items()}
    return dict(run=run.name, cutoff=identity['cutoff'], grid_sha256=sha(pairs),
                opportunities=counts, arms=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    parser.add_argument('--drive', nargs=3, type=Path, action='append', required=True)
    args = parser.parse_args()
    files = [Path(__file__), Path(__file__).with_name('benchmark_alignment.py'),
             Path(__file__).with_name('alignment_pairs.py'), APP/'collab_object_retrieval.py']
    code = {p.name:sha(p) for p in files}
    runs = [trial(*drive) for drive in args.drive]
    if code != {p.name:sha(p) for p in files}:
        raise ValueError('Source changed during stress replay')
    with args.out.open('x') as out:
        json.dump(dict(code=code, seeds=SEEDS, runs=runs), out, allow_nan=False)

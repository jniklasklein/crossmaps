"""Paired retrieval-only reranking stress on the frozen studio growth recipe.

A sequential revisit of one room, NOT independent positive episodes. Pixel
HSV/gradient patches are not learned embeddings or tracked objects. All
peer summaries are available before the first A query. Both cascades are
charged for both entire peer summary banks, not just 16 graph packets.
Cascade nominates by image only. Dual reserves half the same 16 slots
for independent region nominations, backfilling duplicate candidates.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

import benchmark_studio_growth as growth
from benchmark_alignment import APP, sha
from collab_dual_shortlist import DualShortlist
from collab_object_retrieval import ObjectIndex
from collab_shortlist import Shortlist


LIMIT = 16
MODES = ('global', 'cascade', 'graph', 'dual')


class Bank:
    """Independent caches, identical input bytes, no exposure to labels."""

    def __init__(self):
        self.global_only = Shortlist()
        self.cascade = Shortlist()
        self.graph = ObjectIndex()
        self.dual = DualShortlist()
        self.codecs = {m: growth.Library(m) for m in ('global', 'graph')}
        self.digests = {m: hashlib.sha256() for m in self.codecs}
        self.sizes = {m: 0 for m in self.codecs}

    def add(self, frame):
        wire = {m: codec.encode(frame) for m, codec in self.codecs.items()}
        for m, payload in wire.items():
            self.digests[m].update(payload)
            self.sizes[m] += len(payload)
        self.global_only.add_encoded(wire['global'], wire['graph'])
        self.cascade.add_encoded(wire['global'], wire['graph'])
        self.graph.add_encoded(wire['graph'])
        self.dual.add_encoded(wire['global'], wire['graph'])

    def search(self, queries):
        own = Bank()
        methods = {
            'global': lambda key: own.global_only.rank_global(key, self.global_only),
            'cascade': lambda key: own.cascade.rank(key, self.cascade, limit=LIMIT),
            'graph': lambda key: own.graph.rank(key, self.graph, 'graph'),
            'dual': lambda key: own.dual.rank(key, self.dual, limit=LIMIT),
        }
        times = {m: [] for m in MODES}
        ranks = {m: {} for m in MODES}
        for i, frame in enumerate(queries):
            own.add(frame)
            key = frame['id']
            # Rotate timing order without shuffling the causal A prefix.
            j = i % len(MODES)
            for mode in MODES[j:] + MODES[:j]:
                start = time.perf_counter()
                rows = methods[mode](key)
                times[mode].append(1000 * (time.perf_counter() - start))
                ranks[mode][key] = [target for target, _ in rows]
            if not set(ranks['cascade'][key]).issubset(ranks['global'][key][:LIMIT]):
                raise ValueError('Cascade escaped the fixed global shortlist')
            nominees = ranks['dual'][key]
            if len(nominees) != LIMIT or len(set(nominees)) != LIMIT:
                raise ValueError('Dual did not return 16 unique candidates')
            if not set(nominees).issubset(ranks['global'][key]):
                raise ValueError('Dual nominated a view outside the peer bank')
        total = sum(self.sizes.values())
        sizes = dict(self.sizes, cascade=total, dual=total)
        return {
            m: dict(summary_bytes=sizes[m], ranks=ranks[m],
                    first_search_ms=round(times[m][0], 3),
                    search_ms_p50_p95=np.round(np.percentile(times[m], [50, 95]), 3).tolist())
            for m in MODES
        }


def run(out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    studio = growth.studio
    files = [Path(__file__), Path(growth.__file__), Path(studio.__file__),
             Path(__file__).with_name('benchmark_alignment.py'),
             Path(__file__).with_name('alignment_pairs.py')]
    files += [APP / f'collab_{name}.py' for name in (
        'shortlist', 'dual_shortlist', 'object_retrieval', 'retrieval_exchange',
        'geometry', 'visual_matches', 'pnp')]
    files += sorted(studio.ASSETS.glob('*/*_diff_1k.jpg'))
    code = {p.name: sha(p) for p in files}
    frames, cfg, grid, gt = studio.fixture()
    queries = [f for f in frames if f['robot_id'] == 'rover_a']
    references = [f for f in frames if f['robot_id'] == 'rover_b']
    seen = {hashlib.sha256(f['rgb'].tobytes() + f['depth'].tobytes()).hexdigest() for f in frames}
    peer = Bank()
    for frame in references:
        peer.add(frame)
    results, distractors = [], {}
    for room in range(growth.ROOMS[-1] + 1):
        if room in growth.ROOMS:
            n = len(references) + len(distractors)
            digests = {m: d.hexdigest() for m, d in peer.digests.items()}
            results.append(dict(extra_rooms=room, peer_views=n, encoded_sha256=digests,
                                arms=peer.search(queries)))
            print('Ranked', n, 'views', flush=True)
        if room < growth.ROOMS[-1]:
            for frame in growth._distractors(room, references[0], seen):
                distractors[frame['id']] = room
                peer.add(frame)
    positive = growth._judge(references, queries, grid, gt)
    for result in results:
        for row in result['arms'].values():
            growth._score(row, positive, distractors)
        best = result['arms']['global']['best_correct_rank']
        result['shortlist_hits'] = sum(r is not None and r <= LIMIT for r in best.values())
        dual = result['arms']['dual']['best_correct_rank']
        result['dual_shortlist_hits'] = sum(r is not None for r in dual.values())
        print(result['peer_views'], [v['hits'] for v in result['arms'].values()])
    if code != {p.name: sha(p) for p in files}:
        raise ValueError('Source changed during replay')
    report = dict(code=code, seed=growth.SEED, config=cfg, opencv=cv2.__version__, numpy=np.__version__,
                  scope=__doc__, limit=LIMIT,
                  accounting='Peer summary wire bytes needed by each scorer, not RAM or transport. '
                             'Rank only, including first query; excludes encoding and indexing.',
                  captured_sha256=hashlib.sha256(''.join(sorted(seen)).encode()).hexdigest(),
                  queries=len(queries), eligible=len(positive), correct_pairs=sum(map(len, positive.values())),
                  results=results)
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))

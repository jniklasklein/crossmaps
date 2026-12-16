"""E22: allocate fixed extra checks within a shortlist from the optimized map.

Static effective resistance uses all E21 factors, never the pose or expected
success of an unrequested fit. Only request order changes from graph_retro22.
"""
from collections import defaultdict

import numpy as np

from graph_retro22 import LIMITS, SEED, main, schedules


def resistance(motion, edges, shortlist):
    """Unconfirmed pairs are probes of the existing graph, not factors in it."""
    from graph_select22 import kernel

    n = len(edges)
    values = kernel(motion, edges+shortlist, list(range(n)))
    scores = values.diagonal()[n:]
    if not np.isfinite(scores).all() or np.any(scores < 0):
        raise ValueError('Invalid grounded resistance')
    return dict(zip(shortlist, scores))


def allocate(motion, edges, prior, descriptors, old, limits=LIMITS):
    groups = {name: run['ids'] for name, run in motion.items()}
    pool = schedules(groups, prior, descriptors, old, (2*max(limits),))
    nearby = pool[f'pgo_{2*max(limits)}']
    scores = resistance(motion, edges, [p for pairs in nearby.values() for p in pairs])
    rng = np.random.default_rng(SEED)
    plans = defaultdict(dict)
    for (a, b), pairs in nearby.items():
        sim = {(x, y): score for x in groups[a]
               for y, score in descriptors[a].rank(x, descriptors[b], 'global')}
        for n in limits:
            local = pairs[:2*n]
            # Stable ordering keeps closer pairs first in ties. Discard solve noise.
            ranking = dict(pgo=local,
                           resistance=sorted(local, key=lambda p: -round(scores[p], 12)),
                           random=[local[i] for i in rng.permutation(len(local))],
                           dino=sorted(local, key=lambda p: -sim[p]))
            for name, order in ranking.items():
                plans[f'{name}_{n}'][a, b] = order[:n]
    return dict(plans)


if __name__ == '__main__':
    main(allocate, __doc__)

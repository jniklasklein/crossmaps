"""One local E5 visit per agent, exhaustive triples of distinct agents.

Visits come from measured local poses; the agent IDs, camera chronology and
descriptors determine the schedule. No truth, site IDs, or fit labels are
needed to select a triple. Different triples reuse measurements and should
not be counted as independent trials.
"""
from collections import defaultdict
from itertools import combinations

import challenge_aliases as aliases


def cases(frames, grid):
    """Like challenge_aliases.cases, reranking with only three visits visible."""
    visits = defaultdict(list)
    for i,k in enumerate(aliases.e9.sparse.clusters(frames)):
        visits[k].append(i)
    for triple in combinations(visits,3):
        if len({frames[k]['robot_id'] for k in triple}) != 3:
            continue
        indices = sorted(i for k in triple for i in visits[k])
        views = [frames[i] for i in indices]
        bank = {(q,t):grid[i,j] for q,i in enumerate(indices)
                for t,j in enumerate(indices[:q]) if frames[i]['robot_id']!=frames[j]['robot_id']}
        name = 'trio-'+'-'.join(f'{k:03d}' for k in triple)
        yield name,views,bank,aliases._order(views)


def potential(views, bank, order):
    """Necessary, not sufficient, for a triangle: a scheduled fit on each side.

    Only screens three-way witnesses. A failed triple may still allow ordinary
    two-agent decisions. Never use unscheduled or post-hoc graded fits here.
    """
    sides = {frozenset((views[q]['robot_id'],views[t]['robot_id']))
             for q,t in order if bank[q,t]['ok']}
    return len(sides) == 3

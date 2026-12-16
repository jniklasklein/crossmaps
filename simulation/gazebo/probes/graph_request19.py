"""E19 offline request policy. Does not fit poses or score confirmations."""
from math import isfinite


def rerank(order, scores):
    """Reserve slot one, nominate a surviving graph match for slot two.

    Both inputs must be scoped to ONE directed drive/peer lane. E17 emits
    two consecutive requests per query in that lane. A graph may nominate a
    new peer view that never appeared in that lane's original shortlist.
    Input keys are opaque (query, target) IDs, not reference-pose indices.
    Only surviving graph proposals have scores; a larger score is better.
    This preserves request slots, not the cost of computing the graph.
    """
    if len(order) % 2:
        raise ValueError('Expected two request slots per query')
    slots = {}
    for (q, first), (other, second) in zip(order[::2], order[1::2]):
        if q != other or q in slots or first == second:
            raise ValueError('Expected two distinct consecutive requests per query')
        slots[q] = (first, second)

    best = {}
    for (q, target), score in scores.items():
        if q not in slots or not isfinite(score):
            raise ValueError('Expected a finite graph score in this lane')
        first, second = slots[q]
        if target == first:
            continue
        # Prefer the archived second slot on ties, then stable ID order.
        rank = (-float(score), target != second, target)
        if q not in best or rank < best[q]:
            best[q] = rank
    result = []
    for q, (first, second) in slots.items():
        result.append((q, first))
        result.append((q, best[q][2] if q in best else second))
    return result

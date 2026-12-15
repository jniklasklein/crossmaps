"""E11: single-place evidence, not an exemption from the rival test.

A competitor which exists but looks too similar is still a failed challenge.
The only new path is for archives with no competitor on either side. Require
a triangle of mutually corroborating, independently acquired RGB-D pairs.
"""
from collections import defaultdict
from functools import lru_cache

from s3e_replay import e8, ev
from benchmark_alignment_aliases import Trial
from collab_material_evidence import contradiction
from terminal_active_witness import Witness
from challenge_joint import joint


def triples(edges, independent, order):
    """Join three native two-view certificates. Earliest final check wins."""
    before = defaultdict(set)
    for k in independent:
        a,b = e8.covers(edges,k)
        if order[a] >= order[b]:
            raise ValueError('Non-chronological certificate')
        before[b].add(a)
    for c in sorted(before,key=order.get):
        for b in sorted(before[c],key=order.get):
            for a in sorted(before[c] & before.get(b,set()),key=order.get):
                if len({*a,*b,*c}) == 6:
                    yield a,b,c


def isolated(visits, robots):
    """Look at both complete local archives, not just successful matches."""
    places = defaultdict(set)
    for r,v in zip(robots,visits):
        places[r].add(v)
    return {r for r,seen in places.items() if len(seen)==1}


def challenge(frames, visits, poses, edges, order, coherent, raw):
    robots = [f['robot_id'] for f in frames]
    singles = isolated(visits, robots)
    diagnostics = defaultdict(int)
    # Separate controls, not backoff steps. "robust" is the final replay.
    picks = {name:{} for name in ('three','motion','layout','photo')}
    trial = Trial(ev.CONFIG,'global',{})
    history = ev.MajorityHistory(frames)
    witness = Witness(frames)

    @lru_cache(None)
    def moved(i,j):
        for k in (i,j):
            if '_view_thumbnail' not in frames[k]:
                trial._cache_features(frames[k])
        return trial._distinct_views(frames[i],frames[j])

    @lru_cache(None)
    def positive(pair):
        q,t = pair
        return history._edge(frames[q]['id'],frames[t]['id'],poses[pair])

    @lru_cache(None)
    def material(pair):
        q,t = pair
        return contradiction(frames[q],frames[t],poses[pair])

    @lru_cache(None)
    def photo(pair):
        return witness.assess(*pair,poses[pair])

    candidates = set()
    links = {}
    for k in coherent:
        e = edges[k]
        if e8.independent(e,visits) and all(robots[i] in singles for i in e.frames):
            candidates.add(k)
            links[tuple(e.frames[2:])] = e.link
    for triple in triples(edges,candidates,order):
        a,b,c = triple
        link = links[c]
        if link in picks['photo']:
            continue
        picks['three'].setdefault(link,triple)
        # Native corroboration needs a changed view on either side for each
        # edge. Here both archives must additionally demonstrate real change.
        if not all(any(moved(x[side],y[side]) for x,y in ((a,b),(a,c),(b,c)))
                   for side in (0,1)):
            continue
        picks['motion'].setdefault(link,triple)
        if any(material(p) for p in triple) or sum(positive(p) for p in triple)<2:
            continue
        picks['layout'].setdefault(link,triple)
        if any(photo(p) for p in triple):
            picks['photo'].setdefault(link,triple)
    # Remove the positive layout test alone, then remove all scene and
    # free-space guards. Still require exposure separation and all 8 loops.
    _,picks['geometry'],geom = joint(frames,poses,edges,order,raw,singles,lambda _: True,lambda _: False)
    _,picks['guards'],guards = joint(frames,poses,edges,order,coherent,singles,lambda _: True,material)
    picks['joint'],picks['robust'],stats = joint(frames,poses,edges,order,coherent,singles,positive,material)
    diagnostics.update(single_agents=len(singles), independent=len(candidates),joint=stats,
                       geometry=geom,guards=guards,
                       layout_checks=positive.cache_info().misses,
                       material_checks=material.cache_info().misses,
                       photo_checks=photo.cache_info().misses)
    return picks,dict(diagnostics)

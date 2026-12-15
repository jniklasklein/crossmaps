"""Separated witnesses, independent triangles vs one joint fleet assignment.

Post hoc diagnostics on the same cold-start union-approved certificates.
Spatial-only requires a simultaneous choice on every link and applies no
cross-link pose tests. Any/all ask for separated consistent triangles via
one/every third rover, possibly with incompatible completions. Joint also
requires the same edge choices across all triangles. No winning solution
or real-time consensus is inferred.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import cv2

from terminal_clique import RADIUS_M, distinct, indices, locations, solve
from terminal_cycle import ANGLE, CACHE, LIMIT, candidates, read_grid, score, sha, triangles


def compatibility(edges,frames,robots):
    points = [locations(e,frames,robots) for e in edges]
    masks = [0]*len(edges)
    for i,j in combinations(range(len(edges)),2):
        a,b = edges[i],edges[j]
        if a.link==b.link or not set(a.frames).isdisjoint(b.frames):
            continue
        if set(a.link)&set(b.link) and not distinct(points[i],points[j]):
            continue
        masks[i] |= 1<<j
        masks[j] |= 1<<i
    return masks


def spatial_witnesses(edges,n,masks):
    """For each viable choice return one complete assignment proving it."""
    domains = {link:0 for link in combinations(range(n),2)}
    for i,e in enumerate(edges):
        domains[e.link] |= 1<<i

    def complete(options):
        if not options:
            return ()
        smallest = min(options,key=int.bit_count)
        options.remove(smallest)
        for j in indices(smallest):
            rest = complete([d & masks[j] for d in options])
            if rest is not None:
                return (j,)+rest
        return None

    result = {}
    for i,e in enumerate(edges):
        rest = complete([d & masks[i] for k,d in domains.items() if k!=e.link])
        if rest is not None:
            result[i] = (i,)+rest
    return result


def decide(edges,frames,robots):
    n = len(robots)
    if n not in (3,4):
        raise ValueError('Need three or four robots')
    masks = compatibility(edges,frames,robots)
    witnesses = spatial_witnesses(edges,n,masks)
    support = [set() for _ in edges]
    kept = []
    for tri in triangles(edges):
        if not all(masks[i] & (1<<j) for i,j in combinations(tri,2)):
            continue
        kept.append(tri)
        vertices = {r for i in tri for r in edges[i].link}
        for i in tri:
            support[i].update(vertices.difference(edges[i].link))
    any_peer = {i for i,v in enumerate(support) if v}
    all_peers = {i for i,v in enumerate(support) if len(v)==n-2}
    count,joint = (len(kept),any_peer) if n==3 else solve(edges,kept)
    if not joint<=set(witnesses)&all_peers:
        raise ValueError('A joint member is missing a constituent witness')
    arms = dict(spatial_only=set(witnesses),separated_any=any_peer,
                separated_all=all_peers,separated_joint=joint)
    return arms,dict(spatial_witnesses=witnesses,support=[sorted(s) for s in support],
                     triangles=len(kept),joint_assignments=count)


def run(folder,out):
    import terminal_data
    if out.exists():
        raise FileExistsError(out)
    paths = [Path(__file__)] + [Path(__file__).with_name('terminal_'+s+'.py')
                                for s in ('data','eval','cycle','clique')]
    paths += [folder/s for s in (CACHE,'truth.json','score.json','cycle.json','clique.json')]

    def hashes():
        return {p.name:sha(p) for p in paths}

    before = hashes()
    frames = terminal_data.load(folder)
    robots,all_edges = candidates(frames,read_grid(folder,frames))
    decisions = []
    for n in (3,4):
        edges = [e for e in all_edges if max(e.link)<n]
        arms,details = decide(edges,frames,robots[:n])
        decisions.append((n,edges,arms,details))

    clique = json.loads((folder/'clique.json').read_bytes())
    cycle = json.loads((folder/'cycle.json').read_bytes())
    if any(before[k]!=h for k,h in clique['hashes'].items()):
        raise ValueError('Not the same inputs as the clique diagnostic')
    reports = []
    for n,edges,arms,details in decisions:
        prior, = [f for f in cycle['fleets'] if f['robots']==robots[:n]]
        if ([(tuple(c['frames']),tuple(c['direction'])) for c in prior['cases']] !=
                [(e.frames,(e.source,e.target)) for e in edges]):
            raise ValueError('Different scheduled confirmations')
        if n==4 and sorted(arms['separated_joint'])!=clique['arms']['separated']['retained']:
            raise ValueError('Different joint assignments')
        grades = [r['correct_fits'] for r in prior['cases']]
        summaries = {k:score(ids,edges,grades) for k,ids in arms.items()}
        reports.append(dict(robots=robots[:n],baseline=prior['arms']['baseline'],
                            arms=summaries,retained={k:sorted(v) for k,v in arms.items()},**details))
        print(n,details['triangles'],details['joint_assignments'],summaries)
    if before!=hashes():
        raise ValueError('Changed inputs')
    report = dict(scope=__doc__,hashes=before,translation_m=LIMIT,angle_rad=ANGLE,
                  distinct_minimum_m=RADIUS_M,fleets=reports,
                  indices='Indices in cycle.json cases of each subfleet.')
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))

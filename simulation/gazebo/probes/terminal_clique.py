"""End-of-survey four-rover consistency stress test, post hoc.

Select one certificate per unordered pair simultaneously. A K4 assignment
must pass all four triangles under the frozen 18 cm and 7 degree gates.
Report every certificate participating in any such assignment, not a
winning solution. Counts of overlapping assignments are not vote counts.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from terminal_cycle import (ANGLE, CACHE, LIMIT, agrees, candidates,
                            read_grid, score, sha, triangles)
from collab_context_history import RADIUS_M


def locations(edge,frames,robots):
    """Gather both cameras on each side, without querying world data."""
    points = {}
    for offset,robot in enumerate((edge.source,edge.target)):
        views = [frames[i] for i in edge.frames[offset::2]]
        if any(f['robot_id']!=robots[robot] for f in views):
            raise ValueError('Certificate crosses sessions')
        points[robot] = np.array([f['T_local_camera'][:3,3] for f in views])
    return points


def distinct(left,right):
    """All four cross-check distances at a common robot, in its own gauge."""
    common, = left.keys() & right.keys()
    distance = np.linalg.norm(left[common][:,None,:] - right[common][None,:,:],axis=2)
    return bool(distance.min()>=RADIUS_M)


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def solve(edges,accepted):
    """Exact set join, no pruning by frequency, labels, ranks or error.

    Each triangle is ordered (AB,BC,AC) for its sorted vertices A<B<C.
    For a base ABC and each AD, intersect completions of ABD, ACD and BCD
    on the same BD and CD. Bitsets count all joint choices, even if a
    particular certificate occurs in many solutions.
    """
    base = []
    abd,acd,bcd = defaultdict(int),defaultdict(int),defaultdict(int)
    for i,j,k in accepted:
        a,b = edges[i].link
        _,c = edges[j].link
        if edges[k].link!=(a,c) or edges[j].link!=(b,c):
            raise ValueError('Wrong triangle ordering')
        vertices = a,b,c
        if vertices==(0,1,2):
            base.append((i,j,k))
        elif vertices==(0,1,3):
            abd[i,k] |= 1<<j
        elif vertices==(0,2,3):
            acd[i,k] |= 1<<j
        elif vertices==(1,2,3):
            bcd[i,k] |= 1<<j
        else:
            raise ValueError('Need four robots')
    options = defaultdict(list)
    for (ab,ad),choices in abd.items():
        options[ab].append((ad,tuple(indices(choices))))
    participating = count = 0
    for ab,bc,ac in base:
        for ad,choices in options[ab]:
            allowed = acd.get((ac,ad),0)
            if not allowed:
                continue
            used = 0
            for bd in choices:
                cd = bcd.get((bc,bd),0) & allowed
                if cd:
                    count += cd.bit_count()
                    used |= (1<<bd)|cd
            if used:
                participating |= used|(1<<ab)|(1<<bc)|(1<<ac)|(1<<ad)
    return count,set(indices(participating))


def decide(edges,frames,robots):
    if len(robots)!=4:
        raise ValueError('Expected exactly four robots')
    poses = [locations(e,frames,robots) for e in edges]
    independent = set()
    apart = set()
    for i,j in combinations(range(len(edges)),2):
        a,b = edges[i],edges[j]
        if len(set(a.link)&set(b.link))!=1 or not set(a.frames).isdisjoint(b.frames):
            continue
        independent.add((i,j))
        if distinct(poses[i],poses[j]):
            apart.add((i,j))
    triples = list(triangles(edges))
    result = {}
    for name,pairs in (('clique',None),('disjoint',independent),('separated',apart)):
        keep = triples if pairs is None else [
            t for t in triples if all(p in pairs for p in combinations(sorted(t),2))]
        count,selected = solve(edges,keep)
        # Entire links with alternative incompatible transforms must wait.
        links = defaultdict(list)
        for i in selected:
            links[edges[i].link].append(i)
        unambiguous = set()
        for ids in links.values():
            transforms = [edges[i].canonical() for i in ids]
            if all(agrees(a,b) and agrees(np.linalg.inv(a),np.linalg.inv(b))
                   for a,b in combinations(transforms,2)):
                unambiguous.update(ids)
        result[name] = dict(triangles=len(keep),assignments=count,retained=sorted(selected),
                            unambiguous=sorted(unambiguous))
    return result


def run(folder,out):
    import terminal_data
    if out.exists():
        raise FileExistsError(out)
    paths = [Path(__file__),Path(__file__).with_name('terminal_cycle.py'),
             Path(__file__).with_name('terminal_eval.py'),Path(__file__).with_name('terminal_data.py'),
             folder/'cycle.json',folder/'score.json',folder/CACHE,folder/'truth.json']
    def hashes():
        return {p.name:sha(p) for p in paths}

    before = hashes()
    frames = terminal_data.load(folder)
    robots,edges = candidates(frames,read_grid(folder,frames))
    arms = decide(edges,frames,robots)
    # Only now read scored rows; require the previous cycle cohort exactly.
    previous = json.loads((folder/'cycle.json').read_bytes())
    for name in ('terminal_cycle.py','terminal_eval.py','terminal_data.py','score.json',CACHE):
        if previous['hashes'][name]!=before[name]:
            raise ValueError('Different source or checks from cycle audit')
    if previous['truth']!=before['truth.json']:
        raise ValueError('Changed labels')
    prior, = [r for r in previous['fleets'] if r['robots']==robots]
    if ([(tuple(c['frames']),tuple(c['direction'])) for c in prior['cases']] !=
            [(e.frames,(e.source,e.target)) for e in edges]):
        raise ValueError('Different scheduled confirmations')
    grades = [r['correct_fits'] for r in prior['cases']]
    for name,row in arms.items():
        row['summary'] = score(row['retained'],edges,grades)
        row['unambiguous_summary'] = score(row['unambiguous'],edges,grades)
        print(name,row['triangles'],row['assignments'],row['summary'],row['unambiguous_summary'])
    if hashes()!=before:
        raise ValueError('Changed input')
    report = dict(scope=__doc__,hashes=before,translation_m=LIMIT,angle_rad=ANGLE,
                  distinct_minimum_m=RADIUS_M,robots=robots,arms=arms,
                  baseline=prior['arms']['baseline'],indices='Indices in cycle.json four-rover cases.')
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))

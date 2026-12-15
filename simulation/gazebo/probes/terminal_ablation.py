"""Paired four-rover guard ablation, post hoc on one frozen survey.

All arms share retrieval, two-fit checks and transforms. Vetoes only
remove complete certificates, never re-rank the schedule. Third-rover
support must come from certificates surviving the SAME guard. Raw means
no contextual veto, not that retrieval is semantic-free.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from terminal_cycle import (ANGLE, CACHE, CONFIG, LIMIT, Edge, context, episodes,
                            error, grade, jobs, read_grid, score, sha, triangles)
from terminal_clique import RADIUS_M, solve
from terminal_separation import compatibility

GUARDS = ('raw','depth','scene','union')


def collect(frames,grid):
    data = {x['id']:x for x in frames}
    idx = {key:i for i,key in enumerate(data)}
    robots = sorted({f['robot_id'] for f in frames})
    if len(robots)!=4:
        raise ValueError('Need four rovers')
    scheduled = {p:grid[p] for p in jobs(frames)}
    verdicts = context(frames,scheduled)
    lanes = defaultdict(dict)
    for (q,t),fit in scheduled.items():
        if fit['ok']:
            lanes[data[q]['robot_id'],data[t]['robot_id']][q,t] = fit
    edges = []
    passed = {g:set() for g in GUARDS}
    for lane,bank in lanes.items():
        views = [dict(f) for f in frames if f['robot_id'] in lane]
        for first,trigger,active,_ in episodes(views,CONFIG,bank):
            if not active:
                continue
            q,t = trigger
            T = data[t]['T_local_camera'] @ bank[trigger]['T_target_source'] @ np.linalg.inv(data[q]['T_local_camera'])
            raw = Edge(robots.index(lane[0]),robots.index(lane[1]),
                       tuple(idx[k] for k in first+trigger),T)
            for g in GUARDS:
                if g=='raw' or not (verdicts[first][g] or verdicts[trigger][g]):
                    passed[g].add(len(edges))
            edges.append(Edge.decode(raw.packet()))
    return robots,edges,passed


def decide(edges,accepted,apart,passed):
    votes = [set() for _ in edges]
    independent = [set() for _ in edges]
    joint = []
    for tri in accepted:
        if not passed.issuperset(tri):
            continue
        robots = {k for i in tri for k in edges[i].link}
        clean = all(set(edges[i].frames).isdisjoint(edges[j].frames)
                    for i,j in combinations(tri,2))
        if clean and all(apart[i] & (1<<j) for i,j in combinations(tri,2)):
            joint.append(tri)
        for i in tri:
            witness, = robots.difference(edges[i].link)
            votes[i].add(witness)
            if clean:
                independent[i].add(witness)
    arms = {'baseline':passed}
    for prefix,support in (('',votes),('disjoint_',independent)):
        arms[prefix+'any'] = {i for i,v in enumerate(support) if v}
        arms[prefix+'all'] = {i for i,v in enumerate(support) if len(v)==2}
    _,arms['separated_joint'] = solve(edges,joint)
    return arms


def run(folder,out):
    import terminal_data
    if out.exists():
        raise FileExistsError(out)
    paths = [Path(__file__)]+[Path(__file__).with_name('terminal_'+s+'.py')
                              for s in ('data','eval','cycle','clique','separation')]
    paths += [folder/s for s in (CACHE,'truth.json','score.json','cycle.json','clique.json')]

    def hashes():
        return {p.name:sha(p) for p in paths}

    before = hashes()
    frames = terminal_data.load(folder)
    grid = read_grid(folder,frames)
    robots,edges,passed = collect(frames,grid)
    print({k:len(v) for k,v in passed.items()},flush=True)
    apart = compatibility(edges,frames,robots)
    accepted = list(triangles(edges))
    decisions = {g:decide(edges,accepted,apart,ids) for g,ids in passed.items()}

    # Scores and previous decisions are joined only after all arms are fixed.
    cycle = json.loads((folder/'cycle.json').read_bytes())
    clique = json.loads((folder/'clique.json').read_bytes())
    if any(before[k]!=h for k,h in clique['hashes'].items()):
        raise ValueError('Changed input from joint receipt')
    prior, = [f for f in cycle['fleets'] if f['robots']==robots]
    labels = terminal_data.truth(folder,frames)

    def check(i,j):
        a,b = frames[i]['id'],frames[j]['id']
        truth = np.linalg.inv(labels[b]['T_world_camera']) @ labels[a]['T_world_camera']
        return int(grade(error(grid[a,b]['T_target_source'],truth)))

    grades = [check(*e.frames[:2])+check(*e.frames[2:]) for e in edges]
    cases = [dict(frames=list(e.frames),direction=[e.source,e.target],correct_fits=grades[i])
             for i,e in enumerate(edges)]
    for name,ids in decisions['union'].items():
        if name=='baseline':
            chosen = range(len(prior['cases']))
        elif name=='separated_joint':
            chosen = clique['arms']['separated']['retained']
        else:
            chosen = prior['retained'][name]
        signature = lambda row: (row['frames'],row['direction'],row['correct_fits'])
        if (sorted(signature(cases[i]) for i in ids)!=
                sorted(signature(prior['cases'][i]) for i in chosen)):
            raise ValueError('Union did not reproduce: '+name)
    arms = {g:{k:score(ids,edges,grades) for k,ids in d.items()} for g,d in decisions.items()}
    for g,d in arms.items():
        print(g,{k:(v['correct'],v['wrong'],v['mixed']) for k,v in d.items()})
    if before!=hashes():
        raise ValueError('Changed input')
    report = dict(scope=__doc__,hashes=before,translation_m=LIMIT,angle_rad=ANGLE,
                  distinct_minimum_m=RADIUS_M,robots=robots,arms=arms,cases=cases,
                  retained={g:{k:sorted(ids) for k,ids in d.items()} for g,d in decisions.items()},
                  indices='Zero-based indices into cases common to all arms.')
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))

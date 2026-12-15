"""E6: remove whole visits, rerank, test two-view and fleet consistency.

Blind post-fit controls on a single survey, not streaming consensus.
The intended contact graph defines the cut, NOT the allowed matches.
Scores include all six possible unordered links, including absent meetings.
"""
import argparse
from collections import Counter
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

import terminal_data as td
import terminal_sparse_depth
from terminal_cycle import Edge, error, grade, jobs, read_grid, sha
from terminal_sparse_bank import CASES, provenance
from terminal_sparse_cycles import supports
from terminal_drift import drift
from terminal_clique import RADIUS_M

LINKS = tuple(combinations(range(4),2))
# Visit ordinals (zero-based), not capture IDs; see terminal_capture.ROUTES.
VISITS = ((2,1),(4,1),(6,1),(3,5),(5,3),(3,5))
GUARDS = ('raw','depth','scene','union')
FIELDS = ('right','wrong','mixed','clean','contaminated','miss','false_link','has_right','pick_right')


def topology(links):
    degree = sorted(Counter(i for link in links for i in link).values())
    if not degree:
        return 'negative'
    if len(degree)!=4:
        return None
    return {(3,3,3,3):'full',(2,2,3,3):'diamond',(2,2,2,2):'ring',
            (1,2,2,3):'tail',(1,1,2,2):'chain',
            (1,1,1,3):'star'}.get(tuple(degree))


def cuts():
    for k in (6,5,4,3,0):
        for kept in combinations(LINKS,k):
            shape = topology(kept)
            if shape is None:
                continue
            for side in (('none',) if k==6 else ('earlier','later')):
                omit = set()
                for link,visits in zip(LINKS,VISITS):
                    if link not in kept:
                        j = int((visits[0]<visits[1]) == (side=='later'))
                        omit.add((td.FLEET[link[j]],visits[j]))
                yield shape, kept, side, omit


def schedules(frames):
    idx = {f['id']:i for i,f in enumerate(frames)}
    for shape, kept, side, omit in cuts():
        block = [f for f in frames if (f['robot_id'],f['index']//16) not in omit]
        if len(block)!=120-4*(6-len(kept)):
            raise ValueError('Unexpected cut')
        orders = {}
        for name,rank in [('image',jobs),('range',terminal_sparse_depth.jobs)]:
            seq = rank(block)
            orders[name] = {(idx[q],idx[t]):n for n,(q,t) in enumerate(seq)}
            if len(orders[name])!=len(seq):
                raise ValueError('Duplicate check')
        if len(orders['image'])!=len(orders['range']):
            raise ValueError('Unequal check budget')
        yield shape, kept, side, orders


def filter_records(records, order):
    """Only certificates with two scheduled, correctly ordered checks survive."""
    passed = {g:set() for g in GUARDS}
    for i,(frames,_,veto) in enumerate(records):
        a,b = tuple(frames[:2]),tuple(frames[2:])
        if a not in order or b not in order or order[a]>=order[b]:
            continue
        for g in GUARDS:
            if g=='raw' or (not veto if g=='union' else g not in veto):
                passed[g].add(i)
    return passed


def clusters(views):
    """Encode the E5 separation test exactly, using measured poses only.

    Only valid when proximity is transitive. Never round a general continuous
    trajectory to visit IDs. The sparse survey satisfies this in every draw.
    """
    result = []
    for i,f in enumerate(views):
        nearby = [j for j,g in enumerate(views) if f['robot_id']==g['robot_id'] and
                  np.linalg.norm(f['T_local_camera'][:3,3]-g['T_local_camera'][:3,3])<RADIUS_M]
        result.append(tuple(nearby))
    for row in result:
        if any(result[j]!=row for j in row):
            raise ValueError('Nontransitive proximity: need direct distance comparisons')
    return [row[0] for row in result]


def blind(frames, records, plans):
    rover = [td.FLEET.index(f['robot_id']) for f in frames]
    edges = [Edge.decode(Edge(rover[q],rover[t],tuple(ids),np.asarray(T)).packet())
             for ids,T,_ in records for q,t in [ids[2:]]]
    selections = {}
    for i,(_,_,_,orders) in enumerate(plans):
        for name,order in orders.items():
            for guard,ids in filter_records(records,order).items():
                selections[i,name,guard] = ids
    results = supports(edges,selections,visits=clusters(frames))
    for k,ids in selections.items():
        results[k]['two'] = ids
    return edges,results


def earliest(ids,edges,order):
    """One deterministic pick per unordered link AFTER the end-of-survey check.

    Earliest second check; break ties by first check. No selection by truth,
    graph frequency, or number of confirming combinations. Not online latency.
    """
    winners = {}
    for i in ids:
        e = edges[i]
        rank = (order[e.frames[2:]],order[e.frames[:2]],i)
        if e.link not in winners or rank<winners[e.link]:
            winners[e.link] = rank
    return [v[-1] for v in winners.values()]


def judge(ids,edges,grades,kept):
    counts = [0,0,0]
    good,bad = set(),set()
    for i in ids:
        counts[grades[i]] += 1
        (good if grades[i]==2 else bad).add(edges[i].link)
    if not good.issubset(kept):
        raise ValueError('Unexpected accurate fit away from planned overlap')
    return [counts[2],counts[0],counts[1],len(good-bad),
            len(bad.intersection(kept)),len(set(kept)-good-bad),len(bad.difference(kept)),len(good)]


def reproduce(prior,edges,results,grades):
    for guard in GUARDS:
        for new,old in [('two','baseline'),('triangle','any')]:
            expected = sorted((prior['cases'][i]['frames'], prior['cases'][i]['correct_fits'])
                              for i in prior['retained'][guard][old])
            got = sorted((list(edges[i].frames),grades[i]) for i in results[0,'image',guard][new])
            if got!=expected:
                raise ValueError(f'Failed E5 check: {guard}/{new}')


def run(folder, banks, out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    identity = provenance(folder)
    frames = td.load(folder)
    grid = read_grid(folder, frames)
    plans = list(schedules(frames))
    print(len(plans), 'ranked cuts',flush=True)
    layout = [dict(shape=shape,kept=kept,omit=side,checks=len(orders['image']))
              for shape,kept,side,orders in plans]
    files = list(Path(__file__).parent.glob('terminal_sparse*.py')) + [folder/'truth.json',folder/'ablation.json']
    def hashes():
        return {p.name:sha(p) for p in files}
    start = hashes()
    draws = []
    for scale, seed in CASES:
        path = banks/f'bank-{scale}-{seed}.json'
        bank = json.loads(path.read_bytes())
        if bank.pop('inputs')!=identity or (bank['scale'],bank['seed'])!=(scale,seed):
            raise ValueError('Incorrect bank')
        edges,results = blind(drift(frames,seed,scale),bank.pop('records'),plans)
        if not draws:
            labels = td.truth(folder,frames)
            def grade_pair(q,t):
                a,b = frames[q]['id'],frames[t]['id']
                gt = np.linalg.inv(labels[b]['T_world_camera']) @ labels[a]['T_world_camera']
                return int(grade(error(grid[a,b]['T_target_source'],gt)))
        grades = [grade_pair(*e.frames[:2])+grade_pair(*e.frames[2:]) for e in edges]
        if not scale:
            reproduce(json.loads((folder/'ablation.json').read_bytes()),edges,results,grades)
        scores = [dict() for _ in plans]
        for (i,name,g),rows in results.items():
            for test,ids in rows.items():
                choices = earliest(ids,edges,plans[i][3][name])
                metrics = judge(ids,edges,grades,plans[i][1])
                scores[i][f'{name}/{g}/{test}'] = metrics + [sum(grades[k]==2 for k in choices)]
        draws.append(dict(**bank,blind_sha=sha(path),scores=scores))
        print(scale,seed,'scored',flush=True)
    if start!=hashes() or provenance(folder)!=identity:
        raise ValueError('Changed inputs')
    report = dict(inputs=identity,code=start,fields=FIELDS,cuts=layout,draws=draws)
    with out.open('x') as stream:
        json.dump(report,stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','banks','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))

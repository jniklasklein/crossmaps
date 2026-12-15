"""Post hoc end-of-survey check for independent third-rover support.

Use every counterfactual 2-fit confirmation surviving the union guard among
the native top-two per earlier peer. A certificate carries the later trigger's
transform (never selected by accuracy). Triangle support requires the same
map consistency gates at all three robot origins. This is not online consensus,
and overlapping opportunities are neither independent votes nor live rates.
"""
import argparse
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import struct

import cv2
import numpy as np

from terminal_eval import (CACHE, CONFIG, SCORING, context, episodes, error, grade,
                           jobs, policy, read_grid, sha)
from collab_geometry import pose_delta, valid_transform
from collab_retrieval_exchange import _HEADER

# Fixed-size binary record in a pre-negotiated run. Sender/peer IDs, two
# local/remote receipt-index pairs, 3 x 4 doubles (no quantization).
CERT = struct.Struct('<HH4I12d')
LIMIT = CONFIG['transform_agreement_translation']
ANGLE = math.radians(CONFIG['transform_agreement_rotation_deg'])


@dataclass
class Edge:
    source: int
    target: int
    frames: tuple
    T: np.ndarray  # T_targetLocal_sourceLocal

    @property
    def link(self):
        return tuple(sorted((self.source,self.target)))

    def canonical(self):
        return self.T if self.source<self.target else np.linalg.inv(self.T)

    def packet(self):
        return CERT.pack(self.source,self.target,*self.frames,*self.T[:3].flat)

    @classmethod
    def decode(cls,wire):
        a,b,*values = CERT.unpack(wire)
        m = np.eye(4)
        m[:3] = np.asarray(values[4:]).reshape(3,4)
        return cls(a,b,tuple(values[:4]),valid_transform(m))


def agrees(a,b):
    distance, angle = pose_delta(a,b)
    return distance<=LIMIT and angle<=ANGLE


def candidates(frames,grid):
    """No score labels, route, or world poses. Jobs are ordered by receipt and rank."""
    data = {x['id']:x for x in frames}
    idx = {key:i for i,key in enumerate(data)}
    robots = sorted({f['robot_id'] for f in frames})
    scheduled = {p:grid[p] for p in jobs(frames)}
    verdicts = context(frames,scheduled)
    lanes = defaultdict(dict)
    for (q,t),fit in scheduled.items():
        if fit['ok'] and not verdicts[q,t]['union']:
            lanes[data[q]['robot_id'],data[t]['robot_id']][q,t] = fit
    edges = []
    for lane,passed in lanes.items():
        bank = [dict(f) for f in frames if f['robot_id'] in lane]
        for first,trigger,active,_ in episodes(bank,CONFIG,passed):
            if not active:
                continue
            q,t = trigger
            T = data[t]['T_local_camera'] @ passed[trigger]['T_target_source'] @ np.linalg.inv(data[q]['T_local_camera'])
            raw = Edge(robots.index(lane[0]),robots.index(lane[1]),
                       tuple(idx[k] for k in first+trigger),T)
            edges.append(Edge.decode(raw.packet()))
    return robots,edges


def triangles(edges):
    """Yield every consistent triangle of distinct unordered rover links.

    A<B<C by ID. Test T_CA ≈ T_CB @ T_BA, then analogous paths from
    B and C. Translation closure errors depend on the chosen origin so
    checking all three is intentional. The cheap prefix filter compares
    only translations in C and never relaxes the actual pose tests.
    """
    banks = defaultdict(list)
    for i,edge in enumerate(edges):
        banks[edge.link].append((i,edge.canonical()))
    for a,b,c in combinations(sorted({k for p in banks for k in p}),3):
        if not (banks[a,b] and banks[b,c] and banks[a,c]):
            continue
        direct = np.array([T[:3,3] for _,T in banks[a,c]])
        for i,ba in banks[a,b]:
            ab = np.linalg.inv(ba)
            for j,cb in banks[b,c]:
                ca_pred = cb @ ba
                for pos in np.flatnonzero(np.linalg.norm(direct-ca_pred[:3,3],axis=1)<=LIMIT+1e-8):
                    k,ca = banks[a,c][pos]
                    bc = np.linalg.inv(cb)
                    ac = np.linalg.inv(ca)
                    if agrees(ca,ca_pred) and agrees(ab,ac @ cb) and agrees(bc,ba @ ac):
                        yield i,j,k


def decide(edges,n):
    """All compatible witnesses, then the subset with no reused frame."""
    votes = [set() for _ in edges]
    independent = [set() for _ in edges]
    total = distinct = 0
    for tri in triangles(edges):
        total += 1
        robots = {k for i in tri for k in edges[i].link}
        clean = all(set(edges[i].frames).isdisjoint(edges[j].frames)
                    for i,j in combinations(tri,2))
        distinct += int(clean)
        for i in tri:
            witness, = robots.difference(edges[i].link)
            votes[i].add(witness)
            if clean:
                independent[i].add(witness)
    arms = {'baseline':set(range(len(edges)))}
    for prefix,support in (('',votes),('disjoint_',independent)):
        arms[prefix+'any'] = {i for i,v in enumerate(support) if v}
        unanimous = {i for i,v in enumerate(support) if v and len(v)==n-2}
        arms[prefix+'all'] = unanimous
        # Reject the whole link if two independently supported rival
        # transforms cannot agree, checking in BOTH robot gauges.
        grouped = defaultdict(list)
        for i in sorted(unanimous):
            grouped[edges[i].link].append(i)
        unambiguous = set()
        for ids in grouped.values():
            poses = [edges[i].canonical() for i in ids]
            if all(agrees(a,b) and agrees(np.linalg.inv(a),np.linalg.inv(b))
                   for a,b in combinations(poses,2)):
                unambiguous.update(ids)
        arms[prefix+'all_unambiguous'] = unambiguous
    return arms,dict(triangles=total,disjoint_triangles=distinct,
                     support=[sorted(v) for v in votes],
                     disjoint_support=[sorted(v) for v in independent])


def score(ids,edges,grades):
    correct,wrong,mixed = set(),set(),set()
    for i in ids:
        (wrong,mixed,correct)[grades[i]].add(i)
    good = {edges[i].link for i in correct}
    bad = {edges[i].link for i in wrong|mixed}
    return dict(correct=len(correct),wrong=len(wrong),mixed=len(mixed),
                links_with_correct=len(good),links_with_incorrect=len(bad),
                correct_only=sorted(good-bad),incorrect_only=sorted(bad-good),
                both=sorted(good & bad))


def run(folder,out):
    import terminal_data
    if out.exists():
        raise FileExistsError(out)
    paths = [Path(__file__),Path(__file__).with_name('terminal_eval.py'),
             Path(__file__).with_name('terminal_data.py'),folder/CACHE,folder/'score.json']
    def hashes():
        return dict(policy(),**{p.name:sha(p) for p in paths})
    before = hashes()
    frames = terminal_data.load(folder)
    grid = read_grid(folder,frames)
    robots,all_edges = candidates(frames,grid)
    decisions = []
    for n in range(3,len(robots)+1):
        edges = [e for e in all_edges if max(e.link)<n]
        arms,details = decide(edges,n)
        decisions.append((n,edges,arms,details))

    # Join reference data only after every candidate and decision is fixed.
    labels = terminal_data.truth(folder,frames)
    original = json.loads((folder/'score.json').read_bytes())
    if (original['receipt']['grid']!=before[CACHE] or
            original['order']!=[f['id'] for f in frames] or
            original['receipt']['truth']!=sha(folder/'truth.json')):
        raise ValueError('Different source experiment')
    valid = {tuple(d['pair']) for d in original['diagnostics'] if not d['veto']['union']}
    expected = []
    for row in original['lanes']:
        picked = {tuple(p) for p in row['jobs']} & valid
        expected.extend(sorted(a+b) for a,b in row['cold_promotions']
                        if tuple(a) in picked and tuple(b) in picked)
    if sorted(expected)!=sorted(sorted(e.frames) for e in all_edges):
        raise ValueError('Original scheduled opportunities did not reproduce')

    def check(i,j):
        a,b = frames[i]['id'],frames[j]['id']
        truth = np.linalg.inv(labels[b]['T_world_camera']) @ labels[a]['T_world_camera']
        return int(grade(error(grid[a,b]['T_target_source'],truth)))

    reports = []
    for n,edges,arms,details in decisions:
        grades = [check(*e.frames[:2])+check(*e.frames[2:]) for e in edges]
        wire = (CERT.size+_HEADER)*len(edges)*(n-1)
        result = dict(robots=robots[:n],count=len(edges),unicast_wire_bytes=wire,
                      arms={k:score(ids,edges,grades) for k,ids in arms.items()},
                      cases=[dict(frames=e.frames,direction=[e.source,e.target],correct_fits=grades[i])
                             for i,e in enumerate(edges)],
                      retained={k:sorted(v) for k,v in arms.items() if k!='baseline'},**details)
        reports.append(result)
        print(n,len(edges),wire,result['triangles'],result['disjoint_triangles'])
        for k,r in result['arms'].items():
            print(k,r)
    if before!=hashes():
        raise ValueError('Changed code or data during replay')
    with out.open('x') as stream:
        json.dump(dict(scope=__doc__,hashes=before,truth=original['receipt']['truth'],
                       scoring=SCORING,translation_m=LIMIT,rotation_deg=CONFIG['transform_agreement_rotation_deg'],
                       payload_bytes=CERT.size,per_copy_header_bytes=_HEADER,
                       indices='Zero-based receipt indices, then local robot indices. Links unordered.',
                       cost='Each certificate unicast to all other peers; fixed session, excludes prior exchange, MAC and retries.',
                       fleets=reports),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))

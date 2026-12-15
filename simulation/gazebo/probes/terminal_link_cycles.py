"""Timed separated K4 replay on the four-agent lossless gray exchange.

Same reliable FIFO, pinned archive prefixes, staggered captures, no propagation,
compute cost, packet loss or consensus. Cold two-fit certificates, not first
live promotions. A pre-negotiated session identifies peers and receipt slots.
Transmit every eligible two-fit hypothesis immediately, including wrong ones.
First K4 means all agents have a common witness, not a commit or a winner.
"""
import argparse
from collections import defaultdict
from functools import lru_cache, partial
import hashlib
from itertools import combinations
import json
from pathlib import Path
import struct

import cv2
import numpy as np

import terminal_wire as wire
import terminal_cycle as cycle
import terminal_clique as clique

XYZ = struct.Struct('<12d')
PAYLOAD = cycle.CERT.size+XYZ.size
COPY = PAYLOAD+wire._HEADER
MODES = ('gray_split','gray_fleet2','gray_mutual')


def records(frames,robots,edges):
    """Round-trip the binary edge plus the two camera locations per owner."""
    poses = []
    for edge in edges:
        expected = clique.locations(edge,frames,robots)
        packet = edge.packet()+XYZ.pack(*np.stack(list(expected.values())).flat)
        decoded = cycle.Edge.decode(packet[:cycle.CERT.size])
        xyz = np.asarray(XYZ.unpack_from(packet,cycle.CERT.size)).reshape(2,2,3)
        received = {decoded.source:xyz[0],decoded.target:xyz[1]}
        if (len(packet)!=PAYLOAD or PAYLOAD>wire._FRAGMENT or
                decoded.packet()!=edge.packet() or
                any(not np.array_equal(v,received[k]) for k,v in expected.items())):
            raise ValueError('Certificate round trip failed')
        poses.append(received)
    return poses


def separated(edges,poses):
    @lru_cache(None)
    def apart(i,j):
        return set(edges[i].frames).isdisjoint(edges[j].frames) and clique.distinct(poses[i],poses[j])
    return [tri for tri in cycle.triangles(edges)
            if all(apart(i,j) for i,j in combinations(sorted(tri),2))]


class Radio(wire.FIFO):
    def broadcast(self,now,sender,done):
        # Binary record includes IDs; no JSON envelope. Three unicast copies,
        # all queued behind prior traffic, completion at last peer's receipt.
        self.by_kind['certificate'] += 3*COPY
        self.by_sender[sender] += 3*COPY
        self.messages += 3
        self.free = max(self.free,now) + 3*COPY/self.rate
        self.queue.append((self.free,done))


class Replay(wire.Exchange):
    def __init__(self,frames,mode,rate,context,plans,sizes,edges):
        super().__init__(frames,mode,rate,context,plans,sizes)
        if len(self.rovers)!=4:
            raise ValueError('Exactly four peers required')
        self.radio = Radio(rate)
        self.delivered = {}
        self.depends = defaultdict(list)
        for i,edge in enumerate(edges):
            q,t,r,u = (frames[j]['id'] for j in edge.frames)
            if (q,t)==(r,u) or self.owner[q]!=self.owner[r] or self.owner[t]!=self.owner[u]:
                raise ValueError('Expected two distinct checks from one directed lane')
            self.depends[q,t].append(((r,u),i))
            self.depends[r,u].append(((q,t),i))

    def complete(self,pair,now):
        super().complete(pair,now)
        for other,i in self.depends[pair]:
            if other in self.checks:
                self.radio.broadcast(now,self.owner[pair[0]],partial(self.delivered.__setitem__,i))


def evaluator(edges,triples):
    # A subset cannot create witnesses missing from the full set. Dropping
    # non-participants from the *solver* saves time, never network traffic.
    _,possible = clique.solve(edges,triples)
    viable = [t for t in triples if possible.issuperset(t)]

    @lru_cache(None)
    def solve(ids):
        count,used = clique.solve(edges,(t for t in viable if ids.issuperset(t)))
        return dict(assignments=count,retained=sorted(used))

    def evaluate(delivered):
        ordered = sorted(possible.intersection(delivered),key=delivered.get)
        def prefix(n):
            return solve(frozenset(ordered[:n]))
        final = prefix(len(ordered))
        first = None
        if final['assignments']:
            lo,hi = 0,len(ordered)
            while hi-lo>1:
                mid = (lo+hi)//2
                if prefix(mid)['assignments']:
                    hi = mid
                else:
                    lo = mid
            first = dict(time_s=round(delivered[ordered[hi-1]],6),**prefix(hi))
        return dict(first=first,final=final,
                    by_120=prefix(sum(delivered[i]<=wire.DEADLINE for i in ordered)))
    return evaluate


def run(folder,out):
    import terminal_data
    if out.exists():
        raise FileExistsError(out)
    def hashes():
        paths = [Path(__file__),Path(wire.__file__),Path(cycle.__file__),Path(clique.__file__),
                 Path(__file__).with_name('terminal_eval.py'),Path(terminal_data.__file__),
                 wire.APP/'collab_retrieval_exchange.py',folder/wire.CACHE,folder/'truth.json',folder/'wire.json']
        result = {p.name:wire.sha(p) for p in paths}
        features = [(p.name,wire.sha(p)) for p in sorted((folder/'features').glob('*.npz'))]
        result['features'] = hashlib.sha256(json.dumps(features).encode()).hexdigest()
        return result

    before = hashes()
    receipt = json.loads((folder/'wire.json').read_bytes())
    if any(before[k]!=h for k,h in receipt['hashes'].items()):
        raise ValueError('Different source or inputs from verified gray replay')
    frames = terminal_data.load(folder)
    grid = wire.read_grid(folder,frames)
    robots,edges = cycle.candidates(frames,grid)
    print(len(edges),'two-fit certificates',flush=True)
    schedule = wire.queries(frames)
    veto,plans,sizes = wire.verify_split(frames,grid)
    if len(veto)!=receipt['exact_split_passes'] or len(wire.jobs(frames))!=receipt['exact_gray_jobs']:
        raise ValueError('Inconsistent wire cohort')
    for f in frames:
        sizes[f['id']]['gray'] = len(wire.gray_packet(f))
    evaluate = evaluator(edges,separated(edges,records(frames,robots,edges)))
    rows = []
    for mode in MODES:
        for rate in wire.RATES:
            args = frames,mode,rate,veto,plans,sizes
            prior, = [r for r in receipt['results'] if r['n']==4 and r['mode']==mode and r['bps']==rate]
            base = wire.Exchange(*args)
            counts = base.run(schedule)
            if any(prior[k]!=v for k,v in counts.items()):
                raise ValueError('Base exchange differs from wire.json')
            arm = Replay(*args,edges)
            traffic = arm.run(schedule)
            delivered = arm.delivered
            # Added traffic may alter request order, in turn moving first-use
            # sparse assets across packet boundaries. Count this difference too.
            if (arm.expect!=base.expect or
                    traffic['by_kind'].get('certificate',0)!=len(delivered)*3*COPY or
                    (mode=='gray_split' and len(delivered)!=len(edges))):
                raise ValueError(f'Unexpected {mode} schedule: {len(delivered)} of {len(edges)}')
            delta = {k:v-counts['by_kind'].get(k,0) for k,v in traffic['by_kind'].items()
                     if k!='certificate' and v!=counts['by_kind'].get(k,0)}
            if not set(delta).issubset({'sparse_request','sparse_reply'}):
                raise ValueError(f'Unexpected exchange difference: {delta}')
            rows.append(dict(mode=mode,bps=rate,**traffic,base_drain_s=counts['drain_s'],
                             fragmentation_delta=delta,delivered_s={i:round(t,6) for i,t in delivered.items()},
                             certificates=len(delivered),certificates_120=sum(t<=wire.DEADLINE for t in delivered.values()),
                             **evaluate(delivered)))

    # No world coordinates or correctness until every decision has been made.
    truth = terminal_data.truth(folder,frames)
    def correct(i,j):
        a,b = frames[i]['id'],frames[j]['id']
        target = np.linalg.inv(truth[b]['T_world_camera']) @ truth[a]['T_world_camera']
        return int(wire.grade(wire.error(grid[a,b]['T_target_source'],target)))
    grades = [correct(*e.frames[:2])+correct(*e.frames[2:]) for e in edges]
    for row in rows:
        for name in ('first','by_120','final'):
            view = row[name]
            if view:
                view['summary'] = cycle.score(view['retained'],edges,grades)
        print(row['mode'],row['bps'],row['total_bytes'],row['drain_s'],row['certificates'],
              row['first'] and row['first']['time_s'],row['final']['summary'],flush=True)
    if hashes()!=before:
        raise ValueError('Changed inputs during replay')
    report = dict(scope=__doc__,hashes=before,robots=robots,results=rows,deadline_s=wire.DEADLINE,
                  header=wire._HEADER,packet_bytes=PAYLOAD,unicast_bytes=COPY,
                  translation_m=cycle.LIMIT,angle_rad=cycle.ANGLE,minimum_spacing_m=clique.RADIUS_M,
                  cases=[dict(frames=e.frames,direction=[e.source,e.target],correct_fits=grades[i])
                         for i,e in enumerate(edges)])
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))

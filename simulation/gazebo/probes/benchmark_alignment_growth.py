"""Retrieval-only map growth: append other-site negatives to prefix indices.

Use retained cross-maze camera measurements, not labels, for all rankings.
Negative examples are compatible archived twin-room observations transplanted
as prior history of the peer at a separate, non-overlapping site. Each is
eligible once per index; IDs are namespaced per original session. This tests
candidate competition, not physical map size, radio latency, or alignment.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
from time import perf_counter

import cv2
import numpy as np

from alignment_pairs import APP, load_cutoff, read, sha
from benchmark_alignment import ground_truth, hits, load_grid, opportunities
from collab_alignment_policy import fuse, ordered
from collab_backend import Backend
from collab_object_retrieval import HEADER, ObjectIndex, _encode
from collab_retrieval import cue_strength
from collab_retrieval_exchange import _GlobalIndex, _compact_summary

SEEDS = (11, 23, 47)
ARMS = ('global', 'compact', 'graph', 'content', 'hybrid')


def plans(size):
    # Endpoints have no subset uncertainty. Sort selected frames by their
    # original chronology so changing a seed varies membership, not time.
    yield 0, None, []
    for seed in SEEDS:
        order = list(range(size))
        random.Random(seed).shuffle(order)
        for n in (50,100,200):
            if n < size:
                yield n, seed, sorted(order[:n])
    if size:
        yield size, None, list(range(size))


def key(frame):
    return hashlib.sha256(np.ascontiguousarray(frame['rgb'])).digest()


def descriptor(frame, baseline):
    vec = frame['global_descriptor']
    if (frame['feature_space_id'] != baseline or vec is None or vec.shape != (384,)
            or not np.isfinite(vec).all() or not np.linalg.norm(vec)):
        raise ValueError('Missing or incompatible frame descriptor')
    for s in frame['surfaces']:
        for k,n in (('dino',384),('clip',512)):
            if s[k] is not None and (s[k].shape != (n,) or not np.isfinite(s[k]).all()):
                raise ValueError('Incompatible patch descriptor')
    return hashlib.sha256(vec.tobytes()).digest()


def pack(backend, frame, namespace=None):
    backend._cache_features(frame)
    global_index = _GlobalIndex()
    global_index.add(frame)
    if namespace:
        rows = []
        for s in frame['surfaces']:
            # Structural exclusions must be applied BEFORE adding a namespace.
            owner = s.get('entity_id')
            if str(owner).startswith(('mask:', 'floor:', 'wall:')):
                continue
            field = 'entity_id' if owner is not None else 'local_id'
            rows.append(dict(s, **{field: namespace + ':' + str(s[field])}))
        frame = dict(frame, surfaces=rows)
    content = {k:frame[k] for k in ('_surface_features', 'global_descriptor', 'geometry_descriptor')}
    return dict(id=frame['id'], robot=frame['robot_id'], source=frame['source_id'], content=content,
                graph=_encode(frame), compact=_compact_summary(frame),
                global_wire=global_index.encode(frame['id']))


def negatives(backend, sim, space, occupied):
    packets, hashes = [], {}
    inventory = Counter()
    seen_rgb, seen_vec, seen_id = occupied
    for evidence in sorted((sim/'archived-recordings').glob('benchmark-*/evidence')):
        run = evidence.parent.name.removeprefix('benchmark-')
        if not (sim/run/'experiment.json').is_file():
            continue
        exp = read(sim/run/'experiment.json')
        if exp['scenario'] != 'twin_rooms_v1' or exp['run_id'] != run:
            continue
        captures = []
        for path in sorted(evidence.glob('frame-*.npz')):
            inventory['candidates'] += 1
            with np.load(path,allow_pickle=False) as d:
                f = json.loads(d['metadata'].item())
                if path.stem!='frame-'+f['id'] or f['id'] in seen_id:
                    raise ValueError('Duplicate or mismatched capture')
                seen_id.add(f['id'])
                for field in ('rgb','depth','global_descriptor','geometry_descriptor'):
                    f[field] = d[field]
                for i,s in enumerate(f['surfaces']):
                    for field in ('dino','clip','points_camera'):
                        k = f's{i}_{field}'
                        v = d[k] if k in d else None
                        s[field] = v if v is not None and v.size else None
                rgb, vec = key(f), descriptor(f, space)
                if rgb in seen_rgb or vec in seen_vec:
                    inventory['duplicates'] += 1
                    continue
                seen_rgb.add(rgb)
                seen_vec.add(vec)
                # Pool historical sessions on a virtual peer, never in the query index.
                namespace = f['source_id']
                f.update(robot_id='archive', source_id='archive')
                record = pack(backend,f,namespace)
                captures.append((f['stamp_ns'],f['id'],record))
                hashes[f['id']] = sha(path)
                inventory[run] += 1
        packets.extend(packet for _,_,packet in sorted(captures))
    if not packets:
        raise ValueError('No other-site negatives found')
    return packets, inventory, hashes


def rebind(payload, target):
    # ObjectIndex requires one session per side. Namespace in pack keeps
    # every prior track isolated while letting commonness use the whole peer.
    magic, n = HEADER.unpack_from(payload)
    fields = json.loads(payload[HEADER.size:HEADER.size+n])
    fields[:2] = target['robot'], target['source']
    header = json.dumps(fields, separators=(',',':')).encode()
    return HEADER.pack(magic,len(header)) + header + payload[HEADER.size+n:]


class Index:
    def __init__(self):
        self.features = {}
        self.global_index = _GlobalIndex()
        self.graph = ObjectIndex()
        self.compact = ObjectIndex()
        self.size = Counter()

    def insert(self, packet, target=None):
        k = packet['id']
        if k in self.features:
            raise ValueError('Repeated index entry')
        self.features[k] = packet['content']
        for mode, bank, field in (('global',self.global_index,'global_wire'),
                                  ('graph',self.graph,'graph'),('compact',self.compact,'compact')):
            data = packet[field]
            if target and mode!='global':
                data = rebind(data,target)
            bank.add_encoded(data)
            self.size[mode] += len(data)


def rank(backend, packets, extra):
    robots = {p['robot']:p for p in packets}
    own = {r:Index() for r in robots}
    peer = {r:Index() for r in robots}
    for robot, target in robots.items():
        for item in extra:
            peer[robot].insert(item,target)
    ranks = {m:{} for m in ARMS}
    timings = {m:[] for m in ARMS}
    bytes_peer = {m:[] for m in ('global','graph','compact')}
    counts = []
    for p in packets:
        q, robot = p['id'], p['robot']
        left = own[robot]
        left.insert(p)
        right, = (v for k,v in peer.items() if k != robot)
        counts.append(len(right.features))
        for mode in bytes_peer:
            bytes_peer[mode].append(right.size[mode])
        start = perf_counter()
        whole = left.global_index.rank(q,right.global_index,'global')
        a = perf_counter()
        compact = left.compact.rank(q,right.compact,'graph')
        b = perf_counter()
        graph = left.graph.rank(q,right.graph,'graph')
        c = perf_counter()
        content = ordered({k:cue_strength(backend._scores(p['content'],f)) for k,f in right.features.items()})
        d = perf_counter()
        hybrid = fuse(content,graph)
        e = perf_counter()
        for mode,rows,duration in zip(ARMS, (whole,compact,graph,content,hybrid), (a-start,b-a,c-b,d-c,e-b)):
            ranks[mode][q] = [k for k,_ in rows[:5]]
            timings[mode].append(1000*duration)
        peer[robot].insert(p)
    return dict(ranks=ranks, ms=timings, bytes_peer=bytes_peer, count=counts)


def score(results, positive, distractors):
    def successes(rows):
        return {k for k,v in positive.items() if v.intersection(rows[k][:2])}
    summary = []
    for n,seed,r in results:
        arms = {}
        for mode,rows in r['ranks'].items():
            ref = successes(results[0][2]['ranks'][mode])
            current = successes(rows)
            size = r['bytes_peer'].get(mode)
            arms[mode] = dict(hits=hits(rows,positive), lost_at_2=len(ref-current), gained_at_2=len(current-ref),
                              distractor_first=sum(bool(rows[k]) and rows[k][0] in distractors for k in positive),
                              ms_p50_p95=np.percentile(r['ms'][mode],[50,95]).round(3).tolist(),
                              median_peer_bytes=int(np.median(size)) if size else None)
        summary.append(dict(n=n,seed=seed,median_candidates=float(np.median(r['count'])),arms=arms))
    return summary


def evaluate(drives,sim,out):
    cv2.setNumThreads(1)
    backend = Backend()
    occupied = set(),set(),set()
    space = None
    prepared = []
    for run,evidence,pairs in drives:
        frames,_,identity = load_cutoff(run,evidence)
        if space is None:
            space = frames[0]['feature_space_id']
        for f in frames:
            occupied[0].add(key(f))
            occupied[1].add(descriptor(f,space))
            occupied[2].add(f['id'])
        prepared.append(([pack(backend,f) for f in frames],identity))
        del frames
    pool,inventory,hashes = negatives(backend,sim,space,occupied)
    paths = [Path(__file__),Path(__file__).with_name('benchmark_alignment.py'),
             Path(__file__).with_name('alignment_pairs.py')]
    paths.extend(APP/n for n in ('collab_backend.py','collab_object_retrieval.py',
                                 'collab_retrieval_exchange.py','collab_alignment_policy.py','collab_retrieval.py'))
    report = dict(code={p.name:sha(p) for p in paths}, inventory=inventory, feature_space=space,
                  unique=len(pool), inputs=hashes, seeds=SEEDS, runs=[])
    print('unique',len(pool),inventory,flush=True)
    records = []
    for packets,identity in prepared:
        trial = []
        for n,seed,indices in plans(len(pool)):
            result = rank(backend,packets,[pool[i] for i in indices])
            trial.append((n,seed,result))
            print(identity['run'], n, seed, round(sum(result['ms']['graph'])),flush=True)
        records.append(trial)
    # No ranker sees the judge, opportunity set, or verification grid.
    for (run,evidence,pairs),(_,identity),results in zip(drives,prepared,records):
        frames,_,check = load_cutoff(run,evidence)
        if check!=identity:
            raise ValueError('Changed input')
        positive,counts = opportunities(frames,load_grid(pairs,identity,frames),ground_truth(run,frames,identity))
        rows = score(results,positive,set(hashes))
        report['runs'].append(dict(run=run.name,cutoff=identity['cutoff'],grid_sha=sha(pairs),
                                   opportunities=counts,results=rows))
    if report['code']!={p.name:sha(p) for p in paths}:
        raise ValueError('Changed source')
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--drive',nargs=3,action='append',type=Path,required=True)
    parser.add_argument('--sim',type=Path,default=Path(__file__).resolve().parents[1]/'.runtime')
    args = parser.parse_args()
    evaluate(args.drive,args.sim,args.out)

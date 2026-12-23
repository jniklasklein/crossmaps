"""Replay A as revisiting a prior B library, independent of capture interleaving.

Membership of each controlled library is fixed by the experiment design.
Rankers receive only the summaries; no room, pose, truth or RGB-D. Run the
native verifier on ALL reference pairs plus the union of every arm's first
two choices. Grade after ranking. Disjoint rooms are negatives by design.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from alignment_pairs import APP, SCORING, geometry, sha, worker_settings
from benchmark_alignment import grade
from collab_dual_shortlist import DualShortlist
from collab_evaluation import error, rigid
from collab_object_retrieval import ObjectIndex, _encode
from collab_retrieval_exchange import _GlobalIndex, _encode_evidence
from collab_shortlist import Shortlist

LIMIT = 16
VERIFY = dict(min_inliers=12, min_overlap=.25, max_rmse=.065, matcher_mode='auto')
MODES = ('global', 'cascade', 'graph', 'dual')


def opaque(*parts):
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:20]


def surfaces(meta, packet, robot, block):
    rows = []
    for i, row in enumerate(meta['surfaces']):
        owner = row.get('entity_id')
        # Match the existing codec exclusions before anonymizing local names.
        if str(owner).startswith(('mask:', 'floor:', 'wall:')):
            continue
        item = dict(local_id=opaque(robot, block, row['local_id']),
                    entity_id=opaque(robot, block, owner) if owner is not None else None,
                    quality=float(row['quality']), recognition_only=row.get('recognition_only', False))
        for field in ('dino', 'clip', 'points_camera'):
            key = f's{i}_{field}'
            array = packet[key] if key in packet else None
            item[field] = array if array is not None and array.size else None
        for field, width in [('dino',384), ('clip',512)]:
            v = item[field]
            if v is not None and (v.shape != (width,) or not np.isfinite(v).all()):
                raise ValueError(f'Bad {field} descriptor')
        rows.append(item)
    return rows


def load(inputs, features, truth):
    labels, frames = {}, []
    truth_data = json.loads(truth.read_bytes())
    stems = set(truth_data)
    if any({p.stem for p in path.glob('*.npz')} != stems for path in (inputs, features)):
        raise ValueError('Capture, feature and reference inventories differ')
    for stem, record in truth_data.items():
        key = opaque('annex', stem)
        labels[key] = dict(room=int(record['room']), kind=record['kind'],
                           T_world_camera=rigid(record['T_world_camera']))
        with np.load(inputs / (stem + '.npz'), allow_pickle=False) as data, \
                np.load(features / (stem + '.npz'), allow_pickle=False) as packet:
            idx, block = int(data['index']), int(data['block'])
            robot = str(data['robot'].item())
            meta = json.loads(packet['metadata'].item())
            if (meta['id'] != stem or meta['robot_id'] != robot
                    or meta['input_sha256'] != sha(inputs / (stem + '.npz'))
                    or robot not in ('rover_a','rover_b')):
                raise ValueError('Inconsistent feature identity')
            image = data['rgb']
            depth, K = data['depth'], data['K']
            if (image.dtype != np.uint8 or image.shape != (*depth.shape,3)
                    or depth.ndim != 2 or depth.dtype != np.float32
                    or K.shape != (3,3) or not np.isfinite(K).all() or min(K[0,0], K[1,1]) <= 0):
                raise ValueError('Bad camera samples')
            pixels = hashlib.sha256(image.tobytes()+depth.tobytes()).hexdigest()
            if record.get('pixels', pixels) != pixels:
                raise ValueError('Poses are for different camera samples')
            desc = packet['global_descriptor']
            if desc.shape != (384,) or not np.isfinite(desc).all() or not np.linalg.norm(desc):
                raise ValueError('Expected pooled DINO features')
            # Captures store RGB. CrossMaps and its verifier use OpenCV BGR.
            frames.append(dict(id=key, index=idx, block=block, robot_id=robot,
                               source_id=robot+':annex', session_id='annex-'+robot,
                               stamp_ns=int(data['stamp_ns']) if 'stamp_ns' in data else (idx+1)*10**9,
                               rgb=cv2.cvtColor(image,cv2.COLOR_RGB2BGR), depth=depth, K=K,
                               T_local_camera=rigid(data['T_local_camera']),
                               calibration_id=opaque(K.tolist()),
                               feature_space_id=meta['feature_space_id'], global_descriptor=desc,
                               surfaces=surfaces(meta, packet, robot, block)))
    frames.sort(key=lambda f:f['index'])
    if (len(labels) != len(frames) or len({f['index'] for f in frames}) != len(frames)
            or len({f['feature_space_id'] for f in frames}) != 1):
        raise ValueError('Duplicate frame or incompatible encoder')
    queries = [f for f in frames if f['robot_id']=='rover_a']
    peers = [f for f in frames if f['robot_id']=='rover_b']
    refs = {v['room'] for v in labels.values() if v['kind']=='reference'}
    if (len(refs) != 1 or not queries or any(labels[q['id']]['kind']!='reference' for q in queries)
            or not any(labels[t['id']]['kind']=='reference' for t in peers)):
        raise ValueError('Expected one shared reference room')
    return queries, peers, labels


def cohorts(peers, labels):
    rooms = defaultdict(set)
    for frame in peers:
        label = labels[frame['id']]
        rooms[label['kind']].add(label['room'])
    if (set(rooms) != {'reference','varied','similar'} or
            len(set.union(*rooms.values())) != sum(map(len, rooms.values()))):
        raise ValueError('Disjoint room sets required')
    def include(extra):
        selected = rooms['reference'] | set(extra)
        return [f for f in peers if labels[f['id']]['room'] in selected]
    yield 'reference', include([])
    for kind in ('similar', 'varied'):
        for count in (2,4,8):
            if count <= len(rooms[kind]):
                yield f'{kind}_{count}', include(sorted(rooms[kind])[:count])
    yield 'combined', peers


class Library:
    def __init__(self):
        self.image = Shortlist()
        self.cascade = Shortlist()
        self.dual = DualShortlist()
        self.graph = ObjectIndex()
        self.sizes = Counter()
        self.digest = hashlib.sha256()

    def add(self, frame):
        index = _GlobalIndex()
        index.add(frame)
        image = index.encode(frame['id'])
        graph = _encode(frame)
        for bank in (self.image, self.cascade, self.dual):
            bank.add_encoded(image, graph)
        self.graph.add_encoded(graph)
        self.digest.update(image)
        self.digest.update(graph)
        self.sizes.update({'global':len(image), 'graph':len(graph),
                           'cascade':len(image)+len(graph), 'dual':len(image)+len(graph)})


def rank(queries, bank):
    left, right = Library(), Library()
    for f in bank:
        right.add(f)
    methods = {
        'global': lambda key:left.image.rank_global(key, right.image),
        'graph': lambda key:left.graph.rank(key, right.graph, 'graph'),
        'cascade': lambda key:left.cascade.rank(key, right.cascade, limit=LIMIT),
        'dual': lambda key:left.dual.rank(key, right.dual, limit=LIMIT),
    }
    ranks, times = defaultdict(dict), defaultdict(list)
    for i, f in enumerate(queries):
        left.add(f)
        key = f['id']
        shift = i % len(MODES)
        for mode in MODES[shift:] + MODES[:shift]:
            start = time.perf_counter()
            rows = methods[mode](key)
            times[mode].append(1000*(time.perf_counter()-start))
            ranks[mode][key] = [t for t,_ in rows]
            if len(set(ranks[mode][key])) != len(rows):
                raise ValueError('Duplicate candidate')
        if (len(ranks['global'][key]) != len(bank)
                or set(ranks['cascade'][key]) != set(ranks['global'][key][:LIMIT])
                or len(ranks['dual'][key]) != min(LIMIT, len(bank))):
            raise ValueError('Shortlist or eligible library size changed')
    return {m:dict(summary_bytes=right.sizes[m], ranks=ranks[m],
                   search_ms_p50_p95=np.round(np.percentile(times[m],[50,95]),4).tolist(),
                   library_digest=right.digest.hexdigest()) for m in MODES}


def measure(queries, peers, labels, trials, workers):
    pairs = {(q['id'], t['id']) for q in queries for t in peers
             if labels[t['id']]['kind']=='reference'}
    for trial in trials:
        for arm in trial['arms'].values():
            pairs.update((q,t) for q, row in arm['ranks'].items() for t in row[:2])
    frames = {f['id']:f for f in queries+peers}
    def check(pair):
        q, t = pair
        return pair, geometry.verify_rgbd(frames[q],frames[t], **VERIFY)
    checks = defaultdict(dict)
    with worker_settings(len(frames)), ThreadPoolExecutor(max_workers=workers) as pool:
        for (q,t), fit in pool.map(check, sorted(pairs)):
            other = labels[t]['room'] != labels[q]['room']
            row = dict(ok=bool(fit['ok']), correct=False, wrong_room=other,
                       reason=fit.get('reason'))
            if fit['ok']:
                truth = np.linalg.inv(labels[t]['T_world_camera']) @ labels[q]['T_world_camera']
                delta = error(fit['T_target_source'],truth)
                row.update(correct=not other and grade(delta), error_m_deg=list(delta))
            checks[q][t] = row
    return dict(checks)


def score(arm, positive, checks, sizes):
    ranks = arm.pop('ranks')
    best = {q:next((i for i, t in enumerate(ranks[q],1) if t in valid), None)
            for q, valid in positive.items()}
    top = {q:ts[:2] for q,ts in ranks.items()}
    jobs = [(q,t) for q,ts in top.items() for t in ts]
    first = [checks[q][top[q][0]] for q in positive if top[q]]
    wrong = [(q,t) for q,t in jobs if checks[q][t]['ok'] and not checks[q][t]['correct']]
    distinct = {t for _,t in jobs}
    arm.update(hits={str(k):sum(i is not None and i<=k for i in best.values()) for k in (1,2,5,16)},
               best_correct_rank=best, wrong_room_top1=sum(f['wrong_room'] for f in first),
               abstained_top1=len(positive)-len(first), top2=top, checks=len(jobs),
               correct_checks=sum(checks[q][t]['correct'] for q,t in jobs),
               false_checks=len(wrong), false_wrong_room=sum(checks[q][t]['wrong_room'] for q,t in wrong),
               false_queries=len({q for q,_ in wrong}), distinct_fetches=len(distinct),
               top2_evidence_bytes=sum(sizes[t] for t in distinct),
               uncached_top2_evidence_bytes=sum(sizes[t] for _,t in jobs))


def receipt(inputs, features, truth):
    files = [Path(__file__), Path(__file__).with_name('alignment_pairs.py'),
             Path(__file__).with_name('benchmark_alignment.py')]
    files.extend(APP / f'collab_{p}.py' for p in ('geometry','visual_matches','pnp','evaluation',
                 'shortlist','dual_shortlist','object_retrieval','retrieval_exchange'))
    def directory(path):
        rows = [(opaque('annex',p.stem),sha(p)) for p in sorted(path.glob('*.npz'))]
        return hashlib.sha256(json.dumps(rows).encode()).hexdigest()
    return dict(code={p.name:sha(p) for p in files}, truth=sha(truth),
                captures=directory(inputs), features=directory(features))


def run(inputs, features, truth, out, workers=4):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    frozen = receipt(inputs, features, truth)
    queries, peers, labels = load(inputs, features, truth)
    trials = [dict(name=name, peer_views=len(rows),arms=rank(queries, rows))
              for name,rows in cohorts(peers, labels)]
    print('Ranked',len(queries),'queries across',len(trials),'libraries.',flush=True)
    sizes = {t['id']:len(_encode_evidence(t)) for t in peers}
    checks = measure(queries, peers, labels, trials, workers)
    positive = {q:[t for t,row in targets.items() if row['correct']] for q,targets in checks.items()}
    positive = {q:ts for q,ts in positive.items() if ts}
    for trial in trials:
        for arm in trial['arms'].values():
            score(arm, positive, checks, sizes)
        print(trial['name'],{m:v['hits']['2'] for m,v in trial['arms'].items()},flush=True)
    if frozen != receipt(inputs, features, truth):
        raise ValueError('Inputs or code changed')
    report = dict(receipt=frozen, opencv=cv2.__version__,numpy=np.__version__, verifier=VERIFY,
                  scoring=dict(max_translation_m=SCORING['max_translation_m'],
                               max_rotation_deg=SCORING['max_rotation_deg']),
                  scope=__doc__, limit=LIMIT, queries=len(queries), peers=len(peers),
                  feature_space=queries[0]['feature_space_id'], eligible=len(positive),
                  correct_pairs=sum(map(len,positive.values())), positive=positive, checks=checks,
                  denominators='hits and wrong_room_top1: eligible; checks and bytes: all queries. '
                               'Counts are checks, not accepted alignments. Bytes exclude headers. '
                               'Search excludes indexing, matching, inference and transmission.',
                  evidence_bytes=sizes,results=trials)
    print('Eligible',len(positive),'of',len(queries),'queries.',flush=True)
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','features','truth','out'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--workers', type=int, default=4)
    run(**vars(parser.parse_args()))

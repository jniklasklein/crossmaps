"""Pixel-proxy studio scaling stress. No learned features, transport or graph solve.

A frozen peer library of 16 B views plus up to 64 disjoint studio interiors
precedes a sequential 16-view A revisit. There is only ONE true room. All
other rooms are physically disjoint negatives by construction, even when
their shelving and furnishings are nearly indistinguishable. These are
nested retrieval stresses, not additional independent positive trials.
"""
import argparse
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

import alignment_studio as studio
from benchmark_alignment import APP, error, grade, sha
from collab_backend import identifier
from collab_object_retrieval import ObjectIndex, _encode
from collab_retrieval_exchange import _GlobalIndex, _compact_summary

SEED = 20261215
ROOMS = (0, 4, 16, 32, 64)
MODES = ('global', 'graph', 'compact')


def _interior(room,rng):
    # Every fourth interior keeps the shelving and counter arrangement,
    # but not the contents. Others have missing/offset bays, fewer racks,
    # varied shelf heights, changed stock and occlusions. No room ID is
    # drawn or transmitted. Reuse the exact same four base materials.
    alike = room%4 == 0
    yield from list(studio._scene(False))[:5]
    wood = studio._texture('oak_wood_planks')
    plaster = studio._texture('white_plaster_02')
    for j in range(5):
        if not alike and rng.random()<.20:
            continue
        x = -5.7 + 2.32*j
        pitch = .56 if alike else rng.uniform(.51,.68)
        y = 4.50 if alike else rng.uniform(4.16,4.52)
        levels = 4 if alike else int(rng.integers(3,6))
        for edge in (x,x+2.10):
            yield (edge,y+.02,0),(edge+.05,4.99,.16+pitch*levels),wood
        for row in range(levels):
            z = .15+row*pitch
            yield (x,y,z),(x+2.12,5,z+.05),wood
            for col in range(3):
                left = x+.1+col*.66
                n = j*12+row*3+col
                if (n%7==1 if alike else rng.random()<.28):
                    continue
                height = .47-.06*(n%4) if alike else rng.uniform(.23,pitch-.04)
                texture = studio._portfolio(int(rng.integers(64)))
                yield (left,y+.06+.04*(n%3),z+.05),(left+.59,4.98,z+height),texture
    for i,x in enumerate((-4.4,-1.7,1.3,4.0)):
        if not alike and rng.random()<.24:
            continue
        y = 3.28 if i%2 else 3.05
        if not alike:
            x += rng.uniform(-.45,.45)
            y = rng.uniform(2.62,3.38)
        z = .72 if alike else rng.uniform(.49,.94)
        yield (x,y,.11),(x+1.12,y+.61,z),wood
        yield (x-.04,y-.03,z),(x+1.16,y+.65,z+.07),plaster
        yield ((x+.18,y+.08,z+.07),(x+.78,y+.53,z+.47),
               studio._portfolio(int(rng.integers(64))))


def _distractors(room,reference,seen):
    rng = np.random.default_rng(np.random.SeedSequence([SEED,room]))
    scene = list(_interior(room,rng))
    robot = reference['robot_id']
    session = reference['session_id']
    for i in range(16):
        # Start from the B survey envelope, not the query camera poses.
        pose = studio._pose(4.35-.57*i+rng.uniform(-.20,.20),
                            1.08+.25*np.cos(i)+rng.uniform(-.18,.18),
                            -11*np.cos(i*.8)+rng.uniform(-7.,7.))
        rgb,depth = studio._render(pose,scene)
        digest = hashlib.sha256(rgb.tobytes()+depth.tobytes()).hexdigest()
        if digest in seen:
            raise ValueError('Repeated rendered view')
        seen.add(digest)
        feature,rows = studio._observe(rgb,depth)
        key = identifier('keyframe',robot,session,17+room*16+i)
        for j,patch in enumerate(rows):
            patch['local_id'] = f'{key}:{j}'
        yield dict(id=key,robot_id=robot,source_id=reference['source_id'],
                   feature_space_id=reference['feature_space_id'],
                   global_descriptor=feature,surfaces=rows)


class Library:
    def __init__(self,mode):
        self.mode = mode
        self.peer = self.index()
        self.payload = 0
        self.build_s = 0.
        self.digest = hashlib.sha256()

    def index(self):
        return _GlobalIndex() if self.mode=='global' else ObjectIndex()

    def encode(self,frame):
        if self.mode=='global':
            source = _GlobalIndex()
            source.add(frame)
            return source.encode(frame['id'])
        return _compact_summary(frame) if self.mode=='compact' else _encode(frame)

    def add(self,frame):
        start = time.perf_counter()
        wire = self.encode(frame)
        self.peer.add_encoded(wire)
        self.build_s += time.perf_counter()-start
        self.payload += len(wire)
        self.digest.update(wire)

    def rank(self,queries):
        own = self.index()
        mode = 'global' if self.mode=='global' else 'graph'
        times,ranks = [],{}
        for q in queries:
            own.add_encoded(self.encode(q))
            start = time.perf_counter()
            rows = own.rank(q['id'],self.peer,mode)
            times.append(1000*(time.perf_counter()-start))
            ranks[q['id']] = [t for t,_ in rows]
        return dict(summary_bytes=self.payload, build_ms=round(1000*self.build_s,3),
                    encoded_sha256=self.digest.hexdigest(),
                    search_ms_p50_p95=np.round(np.percentile(times,[50,95]),3).tolist(),
                    ranks=ranks)


def _judge(references,queries,grid,gt):
    positive = {}
    for q in queries:
        a = q['id']
        for target in references:
            b = target['id']
            direct = (a,b) in grid
            fit = grid[(a,b) if direct else (b,a)]
            if not fit['ok']:
                continue
            pose = fit['T_target_source']
            expected = np.linalg.inv(gt[b]) @ gt[a]
            if grade(error(pose if direct else np.linalg.inv(pose),expected)):
                positive.setdefault(a,set()).add(b)
    return positive


def _score(row,positive,distractors):
    ranks = row.pop('ranks')
    best = {k:next((i for i,t in enumerate(ranks[k],1) if t in targets),None)
            for k,targets in positive.items()}
    row['best_correct_rank'] = best
    row['hits'] = {str(n):sum(r is not None and r<=n for r in best.values()) for n in (1,2,5)}
    row['wrong_room_top1'] = sum(bool(ranks[q]) and ranks[q][0] in distractors for q in positive)
    row['lookalike_top1'] = sum(bool(ranks[q]) and distractors.get(ranks[q][0],-1)%4==0
                                for q in positive)


def run(out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    files = [Path(__file__),Path(studio.__file__), APP/'collab_object_retrieval.py',
             APP/'collab_retrieval_exchange.py',APP/'collab_geometry.py',APP/'collab_visual_matches.py',
             APP/'collab_pnp.py',Path(__file__).with_name('benchmark_alignment.py')]
    files += sorted(studio.ASSETS.glob('*/*_diff_1k.jpg'))
    code = {p.name:sha(p) for p in files}
    frames,cfg,grid,gt = studio.fixture()
    queries = [f for f in frames if f['robot_id']=='rover_a']
    references = [f for f in frames if f['robot_id']=='rover_b']
    libraries = [Library(mode) for mode in MODES]
    seen = {hashlib.sha256(f['rgb'].tobytes()+f['depth'].tobytes()).hexdigest() for f in frames}
    distractors = {}
    for f in references:
        for lib in libraries:
            lib.add(f)
    results = []
    for room in range(ROOMS[-1]+1):
        if room in ROOMS:
            rows = {lib.mode:lib.rank(queries) for lib in libraries}
            results.append(dict(extra_rooms=room,peer_views=len(references)+len(distractors),arms=rows))
            print('Ranked',len(references)+len(distractors),'views',flush=True)
        if room<ROOMS[-1]:
            for f in _distractors(room,references[0],seen):
                distractors[f['id']] = room
                for lib in libraries:
                    lib.add(f)
    positive = _judge(references,queries,grid,gt)
    for result in results:
        for row in result['arms'].values():
            _score(row,positive,distractors)
        print(result['extra_rooms'],[v['hits'] for v in result['arms'].values()],flush=True)
    if code!={p.name:sha(p) for p in files}:
        raise ValueError('Source changed during replay')
    report = dict(code=code,seed=SEED,config=cfg,opencv=cv2.__version__,numpy=np.__version__,
                  scope='Synthetic HSV/gradient grid retrieval only. Nested distractor banks, not independent trials.',
                  captured_sha256=hashlib.sha256(''.join(sorted(seen)).encode()).hexdigest(),
                  queries=len(queries),eligible=len(positive),correct_pairs=sum(map(len,positive.values())),
                  results=results)
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))

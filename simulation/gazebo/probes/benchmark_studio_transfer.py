"""Frozen studio reranking follow-up: moved racks, fresh cameras and negatives.

One correlated in-family stress, not a new environment or an independent
population. Use the same pixel proxies and rank-only accounting as the
cascade experiment. Neither the movement nor the camera perturbation is
known to the receiving indexes. All 256 true-room pairs are judged after
retrieval. Other rooms are physically disjoint negatives by construction.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from itertools import product
import json
from pathlib import Path

import cv2
import numpy as np

import benchmark_studio_cascade as cascade
from benchmark_alignment import APP, SCORING, sha


growth = cascade.growth
studio = growth.studio
SEED = 20261216
ROOMS = range(64, 128)
VERIFY = dict(min_inliers=12, min_overlap=.25, max_rmse=.065, matcher_mode='auto')


def _survey(r, rng, gt):
    robot = ('rover_a', 'rover_b')[r]
    session = f'stress-{r}'
    scene = list(studio._scene(moved=bool(r)))
    for i, (_, base) in enumerate(studio._route(robot), 1):
        dx, dy, da = rng.uniform((-0.18, -0.18, -8.), (0.18, 0.18, 8.))
        yaw = np.degrees(np.arctan2(base[0, 2], base[1, 2]))
        pose = studio._pose(base[0, 3] + dx, base[1, 3] + dy, yaw + da)
        rgb, depth = studio._render(pose, scene)
        feature, rows = studio._observe(rgb, depth)
        key = studio.identifier('keyframe', robot, session, i)
        for j, patch in enumerate(rows):
            patch['local_id'] = f'{key}:{j}'
        gt[key] = pose
        yield dict(id=key, robot_id=robot, source_id=f'{robot}:{session}', session_id=session,
                   rgb=rgb, depth=depth, K=studio.K.copy(), feature_space_id='pixel-hsv-grad-v1',
                   global_descriptor=feature, surfaces=rows)


def _judge(queries, references, gt):
    def fit(pair):
        q, t = pair
        return (q['id'], t['id']), studio.geometry.verify_rgbd(q, t, **VERIFY)
    with studio.worker_settings(len(gt)), ThreadPoolExecutor(max_workers=4) as pool:
        grid = dict(pool.map(fit, product(queries, references)))
    return growth._judge(references, queries, grid, gt)


def run(out):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    files = [Path(m.__file__) for m in (cascade, growth, studio)]
    files += [Path(__file__), Path(__file__).with_name('benchmark_alignment.py'),
              Path(__file__).with_name('alignment_pairs.py')]
    files += [APP / f'collab_{name}.py' for name in (
        'shortlist', 'dual_shortlist', 'object_retrieval', 'retrieval_exchange',
        'geometry', 'visual_matches', 'pnp', 'evaluation')]
    files += sorted(studio.ASSETS.glob('*/*_diff_1k.jpg'))
    code = {p.name: sha(p) for p in files}
    gt, rng = {}, np.random.default_rng(SEED)
    queries, references = [list(_survey(r, rng, gt)) for r in (0, 1)]
    seen = {hashlib.sha256(f['rgb'].tobytes() + f['depth'].tobytes()).hexdigest()
            for f in queries + references}
    if len(seen) != 32:
        raise ValueError('Expected 32 distinct fresh captures')
    peer = cascade.Bank()
    for frame in references:
        peer.add(frame)
    results, distractors = [], {}
    for rooms in ((), ROOMS):
        for room in rooms:
            for frame in growth._distractors(room, references[0], seen):
                distractors[frame['id']] = room
                peer.add(frame)
        n = len(references) + len(distractors)
        digests = {m: d.hexdigest() for m, d in peer.digests.items()}
        results.append(dict(extra_rooms=len(rooms), peer_views=n, encoded_sha256=digests,
                            arms=peer.search(queries)))
        print('Ranked', n, 'views', flush=True)
    positive = _judge(queries, references, gt)
    for result in results:
        for row in result['arms'].values():
            growth._score(row, positive, distractors)
        best = result['arms']['global']['best_correct_rank']
        result['shortlist_hits'] = sum(r is not None and r <= cascade.LIMIT for r in best.values())
        dual = result['arms']['dual']['best_correct_rank']
        result['dual_shortlist_hits'] = sum(r is not None for r in dual.values())
        print(result['peer_views'], [v['hits'] for v in result['arms'].values()])
    if code != {p.name: sha(p) for p in files}:
        raise ValueError('Source changed during replay')
    report = dict(code=code, seed=SEED, distractor_seed=growth.SEED, rooms=list(ROOMS),
                  config=VERIFY, scoring=SCORING, opencv=cv2.__version__, numpy=np.__version__,
                  scope=__doc__, limit=cascade.LIMIT,
                  captured_sha256=hashlib.sha256(''.join(sorted(seen)).encode()).hexdigest(),
                  queries=len(queries), eligible=len(positive), correct_pairs=sum(map(len, positive.values())),
                  results=results)
    with out.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out', type=Path)
    run(**vars(parser.parse_args()))

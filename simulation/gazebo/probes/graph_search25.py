"""E25: image-only global proposals on an online, synchronized release clock.

Never pass a pose, trajectory or a ground-truth label to the descriptor or
index. Precompute independent descriptors, replaying new reveals one cohort
at a time. No backfill when a late peer arrives.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from itertools import groupby
import json
from pathlib import Path
from threading import Lock
from time import monotonic, sleep
from types import SimpleNamespace

import numpy as np

from collab_retrieval_exchange import _GlobalIndex
from full_data import file_hash, write
from paired_prepare import ORDER


# Wire compatibility label for the isolated E17 global-only index.
SPACE = 'crossmaps_dino_clip_v1_1f43d29eaf95e879eef3'


class CameraEncoder:
    """The E17 one-image DINO path; no ROS node, mask prediction or fusion."""
    def __init__(self):
        import torch
        from crossmaps_v2_node import CrossMapsNode
        from collab_perception import pooled_dino_descriptor
        hub = Path(torch.hub.get_dir())
        repo = hub / 'facebookresearch_dinov2_main'
        weights = hub / 'checkpoints/dinov2_vits14_pretrain.pth'
        if not (repo.is_dir() and weights.is_file() and torch.backends.mps.is_available()):
            raise RuntimeError('Offline DINOv2 cache and Apple MPS required')
        self.weights_hash = file_hash(weights)
        self.device = torch.device('mps')
        model = torch.hub.load(str(repo), 'dinov2_vits14', source='local', pretrained=False)
        model.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.dinov2_model = model.eval().to(self.device).requires_grad_(False)
        self.dinov2_patch_size = 14
        self.inference_lock = Lock()
        self._dinov2_preprocess_rgb = CrossMapsNode._dinov2_preprocess_rgb.__get__(self)
        self._dense = CrossMapsNode.compute_dinov2_dense_features.__get__(self)
        self._pool = pooled_dino_descriptor

    @staticmethod
    def get_parameter(name):
        return SimpleNamespace(value={'dinov2_input_size': 518, 'use_dinov2_features': True}[name])

    def __call__(self, path):
        with np.load(path, allow_pickle=False) as image:
            rgb = np.ascontiguousarray(image['rgb'][..., ::-1])  # stored BGR
        vec = self._pool(self._dense(rgb))
        if vec.shape != (384,) or not np.isfinite(vec).all() or np.linalg.norm(vec) <= 0.:
            raise ValueError(f'No valid camera descriptor for {path.name}')
        return vec


def search(events, descriptors, names=ORDER):
    """events = (elapsed release ns, drive, key). Equal times form one batch."""
    indices = {n: _GlobalIndex() for n in names}
    sizes = {n: dict(global_bytes=0) for n in names}
    pairs = {(a,b): [] for a in names for b in names if a != b}
    requests = []
    seen = set()
    for elapsed, group in groupby(sorted(events), key=lambda e: e[0]):
        now = list(group)
        for _, name, key in now:
            if key in seen or elapsed < 0:
                raise ValueError('Duplicate key or invalid release time')
            seen.add(key)
            index = indices[name]
            index.add(dict(id=key, global_descriptor=descriptors[key], feature_space_id=SPACE))
            sizes[name]['global_bytes'] += 4 + len(index.encode(key))
        for _, name, key in now:
            for peer in names:
                if peer == name:
                    continue
                ranked = indices[name].rank(key, indices[peer], 'global')[:2]
                for rank, (target, cosine) in enumerate(ranked, 1):
                    keys = [key, target]
                    requests.append(dict(elapsed_ns=elapsed, query=name, peer=peer,
                                         keys=keys, rank=rank, cosine=cosine))
                    pairs[name, peer].append(keys)
    links = [dict(query=a, peer=b, order={'global': keys}, verified=[])
             for (a,b),keys in pairs.items()]
    return dict(links=links, requests=requests, sizes=sizes, verified_status='not_run')


def run(job, timeout=3600):
    root, dest = job/'data', job/'results'
    dest.mkdir(exist_ok=True)
    if (dest/'blind.json').exists() or (dest/'dino.npz').exists():
        raise ValueError('Use fresh results')
    start = monotonic()
    encoder = CameraEncoder()
    vectors, events, sources = {}, [], {}
    encoder_seconds = 0.
    print('DINOv2 ready; waiting for centres', flush=True)
    while len(sources) < len(ORDER):
        if monotonic()-start > timeout:
            raise TimeoutError('Incomplete centre indices')
        for name in ORDER:
            source = root/name/'index.json'
            if name in sources or not source.is_file():
                continue
            try:
                run = json.loads(source.read_bytes())
            except json.JSONDecodeError:  # index writer still active
                continue
            before = monotonic()
            if run['name'] != name:
                raise ValueError('Unexpected drive')
            sources[name] = file_hash(source)
            for c in run['centres']:
                key = c['key']
                path = source.parent/(key+'.npz')
                if key in vectors or not key.startswith(name+'_') or file_hash(path) != c['sha256']:
                    raise ValueError(f'Bad source: {key}')
                vectors[key] = encoder(path)
                events.append((int(c['elapsed_ns']), name, key))
            encoder_seconds += monotonic()-before
            print(name, len(run['centres']), 'total', len(vectors), 'seconds', round(encoder_seconds,2), flush=True)
        if len(sources) < len(ORDER):
            sleep(.5)
    with (dest/'dino.npz').open('xb') as f:
        np.savez(f, **vectors)
    output = search(events, vectors)
    output.update(model='dinov2_vits14', weights_sha256=encoder.weights_hash,
                  dino_sha256=file_hash(dest/'dino.npz'), sources=sources,
                  centres=len(events), encoding_s=encoder_seconds)
    write(dest/'blind.json', output)
    print('Requests',len(output['requests']), flush=True)


def rgbd_inputs(job, sources):
    """Project the immutable archive onto pair-local inputs only."""
    frames, events = {}, []
    for name in ORDER:
        index = job/'data'/name/'index.json'
        if file_hash(index) != sources[name]:
            raise ValueError(f'Changed centre index for {name}')
        summary = json.loads(index.read_bytes())
        for c in summary['centres']:
            key = c['key']
            path = index.parent/(key+'.npz')
            if file_hash(path) != c['sha256'] or key in frames:
                raise ValueError(f'Changed centre {key}')
            with np.load(path, allow_pickle=False) as data:
                frames[key] = dict(id=key, robot_id=name, source_id=name, session_id=name,
                                   stamp_ns=c['t'], rgb=data['rgb'], depth=data['depth'],
                                   K=np.asarray(c['K'], dtype=float))
            events.append((int(c['elapsed_ns']), name, key))
    return frames, events


def verify(job, workers):
    """E17 calibrated RGB-D fits only; no context promotion or pose labels."""
    from annex_score import geometry, VERIFY, worker_settings
    results = job/'results'
    if (results/'rgbd.json').exists():
        raise FileExistsError(results/'rgbd.json')
    source = results/'blind.json'
    output = json.loads(source.read_bytes())
    frames, events = rgbd_inputs(job, output['sources'])
    if file_hash(results/'dino.npz') != output['dino_sha256']:
        raise ValueError('Changed descriptors')
    with np.load(results/'dino.npz', allow_pickle=False) as dino:
        replay = search(events, dict(dino))
    if replay['requests'] != output['requests'] or replay['links'] != output['links']:
        raise ValueError('Requests do not match online replay')
    rows = {(row['query'], row['peer']): row for row in output['links']}
    orders = output['requests']
    reasons = Counter()

    def fit(request):
        a, b = request['keys']
        return geometry.verify_rgbd(frames[a], frames[b], **VERIFY)

    start = monotonic()
    print('Verifying', len(orders), 'directed requests with', workers, 'workers', flush=True)
    with worker_settings(len(frames)), ThreadPoolExecutor(workers) as pool:
        for i, (request, result) in enumerate(zip(orders, pool.map(fit, orders)), 1):
            if result['ok']:
                row = rows[request['query'],request['peer']]
                row['verified'].append(dict(keys=request['keys'], camera=result['T_target_source']))
                reasons['verified'] += 1
            else:
                reasons[result['reason']] += 1
            if i % 100 == 0 or i == len(orders):
                print(i, 'of', len(orders), 'fits', reasons['verified'],
                      'seconds', round(monotonic()-start, 1), flush=True)
    output.update(verified_status='all', verifier=VERIFY, checks=len(orders), reasons=reasons,
                  blind_sha256=file_hash(source), verification_s=monotonic()-start)
    write(results/'rgbd.json', output)


def audit(job):
    """Rebuild three prefixes with all subsequent descriptors removed."""
    dest = job/'results'
    full = json.loads((dest/'blind.json').read_bytes())
    if file_hash(dest/'dino.npz') != full['dino_sha256']:
        raise ValueError('Changed descriptors')
    events = []
    for name in ORDER:
        index = job/'data'/name/'index.json'
        if file_hash(index) != full['sources'][name]:
            raise ValueError('Changed index')
        summary = json.loads(index.read_bytes())
        t0 = summary['stamps'][0]
        for c in summary['centres']:
            if c['elapsed_ns'] != c['release_ns'] - t0 or c['release_ns'] < c['t']:
                raise ValueError('Noncausal centre')
            events.append((c['elapsed_ns'], name, c['key']))
    events.sort()
    stamps = {k: t for t, _, k in events}
    for request in full['requests']:
        a, b = request['keys']
        if stamps[a] != request['elapsed_ns'] or stamps[b] > stamps[a]:
            raise ValueError('Future target')
    with np.load(dest/'dino.npz', allow_pickle=False) as features:
        for fraction in (.25, .50, .75):
            cutoff = events[int(fraction*len(events))][0]
            prefix = [e for e in events if e[0] <= cutoff]
            observed = search(prefix, {key: features[key] for _, _, key in prefix})
            expected = [r for r in full['requests'] if r['elapsed_ns'] <= cutoff]
            if observed['requests'] != expected:
                raise ValueError('Prefix changed with archive length')
            print('Prefix match:', cutoff, len(prefix), len(expected), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    action = parser.add_mutually_exclusive_group()
    action.add_argument('--verify', action='store_true', help='Run pair-local checks after retrieval')
    action.add_argument('--audit', action='store_true', help='Test truncated input prefixes')
    parser.add_argument('--workers', type=int, default=7)
    args = parser.parse_args()
    if args.verify:
        verify(args.job, args.workers)
    elif args.audit:
        audit(args.job)
    else:
        run(args.job)

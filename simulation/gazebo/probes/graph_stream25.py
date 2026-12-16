"""E25: chronological decisions. No reference or archive-wide statistics."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path

import cv2
import numpy as np

from benchmark_alignment import Trial
from full_data import file_hash, write
from full_fusion import CONFIG
from graph_cycle20 import links, scheduled_hits
from graph_match25 import load_runs, requests
from graph_trajectory21 import initialize, optimize
from paired_prepare import ORDER

CHANNELS = ('rgbd', 'texture', 'local', 'graph')


def thumbnails(job, frames):
    views = {}
    for key, c in frames.items():
        path = job/'data'/c['name']/(key+'.npz')
        if file_hash(path) != c['sha256']:
            raise ValueError('Different camera')
        with np.load(path, allow_pickle=False) as data:
            gray = cv2.resize(cv2.cvtColor(data['rgb'], cv2.COLOR_BGR2GRAY), (64,48)).astype(np.float32)
        views[key] = dict(T_local_camera=c['camera'],
                          _view_thumbnail=(gray-float(gray.mean()))/max(10., float(gray.std())))
    return views


def combine(rows, visual, frames):
    for row in rows:
        q, k = row['keys']
        if (q, k) in visual:
            T = frames[q]['level_camera'] @ np.linalg.inv(visual[q,k]) @ np.linalg.inv(frames[k]['level_camera'])
            row['rgbd'] = dict(T=T)
        else:
            row['rgbd'] = None
    return rows


def proofs(rows, frames, views):
    """A proof is issued on the newer request only, with an earlier witness.
    Intersections are pairwise; no ranking, voting or future rescoring.
    """
    trial = Trial(CONFIG, 'global', {})
    events = []
    lanes = defaultdict(dict)
    for i, row in enumerate(rows):
        key = tuple(row['keys'])
        lane = tuple(frames[k]['name'] for k in key)
        for channel in CHANNELS:
            if channel == 'texture' and row[channel] is not None:
                # The E20 near/adaptive confirmation arm has a separate
                # estimated range gate. Retain all returned fits for scoring.
                if np.linalg.norm(np.asarray(row[channel]['T'])[:2,3]) > 10.:
                    continue
            if row[channel] is not None:
                lanes[lane, channel][key] = i
    for (lane, channel), indices in lanes.items():
        fits, sources = {}, {}
        for (q, k), i in indices.items():
            item = rows[i][channel]
            fits[q,k] = (np.linalg.inv(frames[k]['level_camera']) @
                         np.linalg.inv(item['T']) @ frames[q]['level_camera'])
            sources[q,k] = tuple(set(x) for x in item.get('support', ()))
        edges = links(fits, sources, views, trial)
        rule = 'reuse' if channel == 'rgbd' else 'disjoint'
        for a,b in scheduled_hits(list(fits), edges['local',rule]):
            events.append(dict(lane=lane, channel=channel, earlier=indices[a], now=indices[b],
                               at=frames[b[0]]['elapsed_ns']))
    return sorted(events, key=lambda e: (e['now'], CHANNELS.index(e['channel']), e['earlier']))


def components(names, edges, frames):
    groups = [{n} for n in names]
    for i, j, _, _ in edges:
        a, b = frames[i]['name'], frames[j]['name']
        left, right = [next(g for g in groups if n in g) for n in (a, b)]
        if left is not right:
            left.update(right)
            groups.remove(right)
    return [[n for n in names if n in g] for g in groups]


def replay(rows, events, frames):
    """Fit on new factors only. Between decisions propagate by relative motion.
    Release current relative positions, never rewrite them when maps change.
    """
    by_time = defaultdict(list)
    for event in events:
        by_time[event['at']].append(event)
    accepted, fitted, motion = {}, {}, {}
    samples, factors = [], []
    seq = sorted(frames, key=lambda k: (frames[k]['elapsed_ns'], k))
    for clock, group in groupby(seq, key=lambda k: frames[k]['elapsed_ns']):
        arrivals = list(group)
        for key in arrivals:
            c = frames[key]
            run = motion.setdefault(c['name'], dict(ids=[], level=[]))
            T = c['level']
            if run['ids']:
                T = fitted[run['ids'][-1]] @ np.linalg.inv(run['level'][-1]) @ T
            run['ids'].append(key)
            run['level'].append(c['level'])
            fitted[key] = T
        before = len(accepted)
        for e in by_time.pop(clock, ()):
            for idx in (e['earlier'], e['now']):
                q, k = rows[idx]['keys']
                if q not in fitted or k not in fitted:
                    raise ValueError('Unreleased factor')
                pair = frozenset((q,k))
                if pair not in accepted:
                    channel = e['channel']
                    # Preserve E21's residual convention and noise frame.
                    accepted[pair] = k, q, np.linalg.inv(rows[idx][channel]['T']), channel
                    factors.append(dict(at=clock, index=idx, channel=channel))

        names = [n for n in ORDER if n in motion]
        groups = components(names, accepted.values(), frames)
        if len(accepted) != before:
            for comp in groups:
                if len(comp) == 1:
                    continue
                edges = [e for e in accepted.values() if frames[e[0]]['name'] in comp]
                init = initialize(motion, edges, comp)
                fitted.update(optimize(motion, edges, comp, init, motion[comp[0]]['ids'][0]))
        for key in arrivals:
            n = frames[key]['name']
            connected = next(g for g in groups if n in g)
            for m in names:
                if m != n:
                    other = motion[m]['ids'][-1]
                    rel = np.linalg.inv(fitted[key]) @ fitted[other] if m in connected else None
                    samples.append(dict(at=clock, keys=[key,other], T=rel))
    if by_time:
        raise ValueError('Decision not on release clock')
    return dict(events=events, factors=factors, samples=samples, final=fitted, components=groups)


def freeze(job, raw, path, received=False):
    results = job/('received' if received else 'results')
    _, frames = load_runs(job, raw, received)
    src = results/('raw.json' if raw else 'online.json')
    verified = results/'rgbd.json'
    data, rgbd = [json.loads(p.read_bytes()) for p in (src, verified)]
    order = list(requests(job, frames, received=received))
    rows = data['predictions']
    if (data['raw'] != raw or data['order'] != file_hash(results/'blind.json')
            or rgbd['blind_sha256'] != data['order'] or rgbd['checks'] != len(rows)
            or [tuple(r['keys']) for r in rows] != order):
        raise ValueError('Inconsistent requests or motion arm')
    visual = {tuple(v['keys']): v['camera'] for link in rgbd['links'] for v in link['verified']}
    combine(rows, visual, frames)
    events = proofs(rows, frames, thumbnails(job, frames))
    output = replay(rows, events, frames)
    write(path, dict(output, raw=raw, rows=rows, order=data['order'],
                     fit_hash=file_hash(src), rgbd_hash=file_hash(verified)))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('path', type=Path)
    cli.add_argument('--raw', action='store_true')
    cli.add_argument('--received', action='store_true')
    freeze(**vars(cli.parse_args()))

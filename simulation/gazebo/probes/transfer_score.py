"""E10: score immutable camera fits, separately from any cross-agent decisions.

First repeat the verifier on *all* earlier cross-agent pairs, without the
reference file. This expensive diagnostic has no path back to a live arm.
Then open the camera references for the two-fit link test and visibility audit.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import s3e_replay as e9
from s3e_replay import ev


def bind(folder, packet):
    frames = e9.load(folder)
    inventory = {f['id']: {k:f[k] for k in ('robot_id', 'stamp_ns', 'epoch',
                                            'input_sha256', 'feature_sha256')} for f in frames}
    if packet['inputs'] != inventory or packet['code'] != e9.policy():
        raise ValueError('Replay has different inputs or code')
    if packet['order'] != [f['id'] for f in e9.survey(frames)[0]]:
        raise ValueError('Incorrect replay order')
    return frames


def exhaustive(frames, workers):
    ids = {f['id']:i for i,f in enumerate(frames)}
    pairs = [(ids[a['id']],ids[b['id']]) for a,b in ev.all_pairs(frames)]
    with ev.worker_settings(len(frames)):
        grid = e9.verify(frames, pairs, workers)
    return {(frames[q]['id'],frames[t]['id']):row for (q,t),row in grid.items()}


def label(fit, truth):
    if not fit['ok']:
        return dict(outcome='rejected')
    estimate = ev.rigid(fit['T_target_source'])
    if truth is None:
        return dict(outcome='unscored')
    delta = ev.error(estimate, truth)
    return dict(outcome='correct' if ev.grade(delta) else 'wrong', m=delta[0], deg=delta[1])


def summarize(rows):
    counts = Counter(row['outcome'] for row in rows)
    return dict(checks=len(rows), verified=len(rows)-counts['rejected'],
                correct=counts['correct'], wrong=counts['wrong'], unscored=counts['unscored'])


def assess_links(chosen, fits):
    rows = []
    for q,t,u,v in chosen:
        if (q,t) == (u,v):
            raise ValueError('Duplicate fit in certificate')
        outcomes = {fits[q,t]['outcome'], fits[u,v]['outcome']}
        if 'rejected' in outcomes:
            raise ValueError('Selected a rejected pair')
        # A known wrong constituent falsifies the certificate on its own.
        result = ('wrong' if 'wrong' in outcomes else
                  'unscored' if 'unscored' in outcomes else 'correct')
        rows.append(dict(frames=[q,t,u,v], outcome=result))
    return dict(**summarize(rows), links=rows)


def local_control(frames, poses):
    """First associated capture anchors each track; no scale fit or gap bridging."""
    origin, errors = {}, {}
    for frame in frames:
        truth = poses[frame['id']]
        if truth is None:
            continue
        robot = frame['robot_id']
        track = robot,frame['epoch']
        local = frame['T_local_camera']
        rows = errors.setdefault(robot, [])
        if track not in origin:
            origin[track] = truth @ np.linalg.inv(local)
        else:
            rows.append(ev.error(origin[track] @ local, truth))
    result = {}
    for robot,rows in errors.items():
        result[robot] = dict(anchors=sum(k==robot for k,_ in origin), evaluated=len(rows),
                             rmse_m=float(np.sqrt(np.mean([m*m for m,_ in rows]))) if rows else None,
                             rmse_deg=float(np.sqrt(np.mean([d*d for _,d in rows]))) if rows else None)
    return result


def evaluate(frames, packet, reference, grid):
    if set(reference) != {f['id'] for f in frames}:
        raise ValueError('Reference inventory mismatch; mark missing poses explicitly as null')
    poses = {k:ev.rigid(value) if value is not None else None for k,value in reference.items()}
    clouds = {f['id']:ev.geometry.depth_points(
        f['depth'],f['K'],stride=ev.SCORING['ray_stride'])[0] for f in frames}
    visible, truth, audit = set(), {}, {}
    for a,b in ev.all_pairs(frames):
        q,t = pair = a['id'],b['id']
        T = None
        if poses[q] is not None and poses[t] is not None:
            T = np.linalg.inv(poses[t]) @ poses[q]
            fraction = min(ev.geometry._visible_depth_score(clouds[q],T,b)['overlap'],
                           ev.geometry._visible_depth_score(clouds[t],np.linalg.inv(T),a)['overlap'])
            if fraction >= ev.SCORING['min_directional_fraction']:
                visible.add(pair)
        truth[pair] = T
        audit[pair] = label(grid[pair], T)
    if set(grid) != set(audit):
        raise ValueError('Extra pairs in exhaustive grid')
    correct = {p for p,v in audit.items() if v['outcome']=='correct'}
    order = packet['order']
    kept = set(order)

    def report(rows, pool):
        if not rows.keys() <= pool:
            raise ValueError('A match is not an earlier cross-agent pair')
        def coverage(pairs):
            return dict(pairs=len(pairs), queries=len({q for q,_ in pairs}))
        return dict(**summarize(list(rows.values())), possible=len(pool),
                    with_reference=sum(truth[p] is not None for p in pool),
                    overlap=coverage(pool & visible), retrieved_overlap=coverage(visible & rows.keys()),
                    verifiable=coverage(pool & correct), retrieved_correct=coverage(
                        {p for p,v in rows.items() if v['outcome']=='correct'}),
                    grid_disagreement=sum(v['outcome']!=audit[p]['outcome'] for p,v in rows.items()),
                    scored_fits=[dict(pair=p, **v) for p,v in rows.items() if v['outcome']!='rejected'])

    all_rows = {tuple(row['pair']):label(row,truth[tuple(row['pair'])])
                for row in packet['all_observations']['pairs']}
    if list(all_rows) != list(ev.jobs(frames)):
        raise ValueError('Unexpected top-two retrieval schedule')
    scores, guards = {}, {}
    for row in packet['fits']:
        q,t = pair = tuple(row['pair'])
        scores[pair] = label(row,truth[order[q],order[t]])
        if row['ok']:
            guards[pair] = row['veto']
    selected = {p for p in truth if set(p) <= kept}
    results = {}
    for name,arm in packet['results'].items():
        pairs = list(map(tuple,arm['order']))
        scored = {(order[q],order[t]):scores[q,t] for q,t in pairs}
        results[name] = dict(
            **report(scored, selected),
            vetoed={k:summarize([scores[p] for p in pairs if p in guards and guards[p][k]])
                    for k in ('scene','depth','union')},
            picks={k:assess_links(picks, scores) for k,picks in arm['picks'].items()})
    return dict(scoring=ev.SCORING, associated=sum(p is not None for p in poses.values()),
                local=local_control(frames,poses),
                exhaustive_rejections=Counter(row['reason'] for row in grid.values() if not row['ok']),
                exhaustive=report(audit,set(truth)), all_observations=report(all_rows,set(truth)),
                results=results)


def references(folder, manifest):
    """Alternative reference origins may change scores, never the chosen fits."""
    for key in ('reference', 'reference_lidar'):
        digest = key+'_sha256'
        if key != 'reference' and digest not in manifest:
            continue
        path = folder/(key+'.json')
        if ev.sha(path) != manifest[digest]:
            raise ValueError('Reference changed after adaptation')
        yield key, json.loads(path.read_bytes())


def run(folder, workers):
    replay = folder/'replay.json'
    out = folder/'score.json'
    if out.exists():
        raise FileExistsError(out)
    digest = ev.sha(replay)
    packet = json.loads(replay.read_bytes())
    frames = bind(folder, packet)
    grid = exhaustive(frames, workers)
    if packet['code'] != e9.policy() or digest != ev.sha(replay):
        raise ValueError('Replay or verifier changed during audit')
    adapter = folder/'adapter.json'
    manifest = json.loads(adapter.read_bytes())
    scored = {name:evaluate(frames, packet, ref, grid)
              for name,ref in references(folder, manifest)}
    result = scored.pop('reference')
    result.update(replay_sha256=digest, reference_sha256=manifest['reference_sha256'],
                  adapter_sha256=ev.sha(adapter), sensitivity=scored)
    with out.open('x') as stream:
        json.dump(ev.plain(result), stream, allow_nan=False, separators=(',',':'))
        stream.write('\n')
    for key in ('exhaustive','all_observations'):
        print(key,{k:v for k,v in result[key].items() if k!='scored_fits'})
    for key,arm in result['results'].items():
        print(key,arm['verified'],arm['correct'],arm['wrong'],
              {k:v['links'] for k,v in arm['picks'].items() if v['links']})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--workers',type=int,default=5)
    run(**vars(parser.parse_args()))

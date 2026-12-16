"""E22 held-out scene witnesses for *competing* E19 graph placements.

Offline, canonical direction b->a. Geometry proposes; only an explicit
request can reveal a target depth/part. No reference enters predict().
This is a fixed incremental payload model, not an end-to-end wire test.
"""
import argparse
from collections import defaultdict, Counter
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from full_data import file_hash, write
from full_rescue import Bank
from full_semantic import load_frames
from graph_rules19 import models, transform
from mv_roman_graph import decode
from paired_metrics import gravity
from paired_prepare import dumps


SLOTS = 8
ORDERS = ('passive', 'similar', 'disagreement')
CHECKS = ('geometry', 'dino', 'clip', 'dino_shuffled', 'clip_shuffled')


def unit(x):
    n = np.linalg.norm(x)
    if not 0 < n < np.inf:
        raise ValueError('Bad appearance vector')
    return x / n


def parts(frame, c):
    """One measured point near the median per owner and capture, before alignment."""
    seen = set()
    for s in sorted(frame['surfaces'], key=lambda x: -x['quality']):
        p = s['points_camera']
        owner = ('entity', s['entity_id']) if s['entity_id'] else ('part', s['local_id'])
        if (owner in seen or s.get('recognition_only') or not .3 <= s['quality'] <= 1
                or p is None or s['dino'] is None or s['clip'] is None):
            continue
        p = p[np.isfinite(p).all(axis=1) & (p[:, 2] >= .4) & (p[:, 2] <= 10.)]
        if len(p) < 3 or any(np.linalg.norm(s[k]) == 0 for k in ('dino', 'clip')):
            continue
        representative = p[np.linalg.norm(p - np.median(p, axis=0), axis=1).argmin()]
        xyz = c['camera'][:3, :3] @ representative + c['camera'][:3, 3]
        seen.add(owner)
        yield SimpleNamespace(owner=owner, key=c['key'], xyz=xyz, dino=unit(s['dino']),
                              clip=unit(s['clip']))


def archive(job, bank):
    """Read one drive at a time; split shared camera metadata from private payloads."""
    public, private, tracks, spaces = {}, {}, {}, set()
    for name, run in bank.runs.items():
        root = job / 'data'
        tracks[name] = decode((root / name / 'tracks.bin').read_bytes())['objects']
        manifest = json.loads((root / name / 'features.json').read_bytes())
        stream = load_frames(root, name, job / 'surveys' / name)
        for c, f in zip(run['centres'], stream, strict=True):
            key = c['key']
            if (f['id'] != key or manifest['features'][key] != f['feature_hash']
                    or f['depth'].shape != (480, 640)):
                raise ValueError('Mismatched sensor archive')
            spaces.add(f['feature_space_id'])
            public[key] = SimpleNamespace(eye=c['camera'][:3, 3],
                                          projection=c['K'] @ np.linalg.inv(c['camera'])[:3],
                                          global_code=unit(f['global_descriptor']))
            private[key] = SimpleNamespace(depth=f['depth'].astype(np.float16),
                                           rows=list(parts(f, c)))
    if len(spaces) != 1:
        raise ValueError('Mixed descriptor spaces')
    return public, private, tracks


def competing(A, B):
    """A,B express the same source centre in a single target drive frame."""
    return (np.linalg.norm(A[:3, 3]-B[:3, 3]) > 1.
            or A[:2, 0] @ B[:2, 0] < np.cos(np.radians(5.)))


def contests(bank, rows, ids):
    levels = {k: gravity(c['body']) for k, c in bank.centres.items()}
    ix = {k: i for i, k in enumerate(levels)}
    grouped = defaultdict(list)
    for idx, row in rows.items():
        a, b = bank.keys[idx]
        grouped[bank.centres[a]['name'], b].append((idx, row))
    for (name, b), entries in grouped.items():
        fits = []
        for idx, row in sorted(entries, key=lambda x: -x[1][6]):
            a, _ = bank.keys[idx]
            T = transform(row)
            pose = levels[a] @ T
            if fits and not competing(fits[0].pose, pose):
                continue
            corr = row[11:].astype(int)
            left = np.flatnonzero(corr >= 0)
            right = corr[left]
            u, v = ids[ix[a], left], ids[ix[b], right]
            if len(left) != row[5] or min(u.min(), v.min()) < 0:
                raise ValueError('Missing fitting tracks')
            fits.append(SimpleNamespace(a=a, b=b, T=T, pose=pose, U=u, V=v,
                                        motion=pose @ np.linalg.inv(levels[b])))
            if len(fits) == 2:
                yield name, b, fits
                break


def held_out(centres, anchor, tracks, used):
    """Exclude every exposure contributing to either fit, not just its centre."""
    blocked = {i for t in used for i in tracks[t]['ids']}
    return [c['key'] for c in centres if c['index'] not in blocked
            and abs(c['t'] - anchor['t']) <= 150e9
            and np.linalg.norm(c['camera'][:3, 3]-anchor['camera'][:3, 3]) < 30.]


def separate(rows, tracks, used):
    """Never use parts on/near the upright supports of either solution."""
    xy = np.array([tracks[t]['xy'] for t in used])
    radius = np.array([max(.6, .2 + tracks[t]['width']/2) for t in used])
    return [p for p in rows if np.all(np.linalg.norm(xy-p.xyz[:2], axis=1) > radius)]


def project(public, keys, xyz):
    """A frustum is an opportunity, not a visibility measurement."""
    if not keys:
        return []
    uvz = np.stack([public[k].projection for k in keys]) @ np.r_[xyz, 1.]
    x, y, z = uvz.T
    valid = (.4 <= z) & (z <= 10.) & (z <= x) & (x < 639*z) & (z <= y) & (y < 479*z)
    return [(keys[i], int(x[i]/z[i]), int(y[i]/z[i]), z[i]) for i in np.flatnonzero(valid)]


def schedule(source, cameras, motions, public, order, slots=SLOTS):
    """Only requester parts and public camera headers; no remote depth or masks."""
    plans = []
    for p in source:
        points = [M[:3, :3] @ p.xyz + M[:3, 3] for M in motions]
        views = [project(public, keys, x) for keys, x in zip(cameras, points)]
        if not any(views):
            continue
        if order == 'passive':
            rank = (0,)
        elif order == 'similar':
            rank = (max(public[p.key].global_code @ public[k].global_code
                        for group in views for k, *_ in group),)
        elif order == 'disagreement':
            # Prefer two testable alternatives; maximize separation of predictions.
            rank = (all(views), np.linalg.norm(points[0] - points[1]))
        else:
            raise ValueError(order)
        plans.append((rank, p, list(zip(points, views))))
    selected, owners, frames = [], set(), set()
    for fresh in (True, False):
        for _, p, probes in sorted(plans, key=lambda x: x[0], reverse=True):
            if p.owner in owners or (fresh and p.key in frames):
                continue
            selected.append((p, probes))
            owners.add(p.owner)
            frames.add(p.key)
            if len(selected) == slots:
                return selected
    return selected


def response(xyz, views, private, allowed):
    """Local target search: no requester descriptors, only the predicted point."""
    closest, answer = .5, None
    for key, x, y, z in views:
        depth = private[key].depth[y-1:y+2, x-1:x+2].astype(float)
        if (np.abs(depth - z) <= .5).sum() < 5:
            continue  # occluded, missing or different depth: no positive vote
        group = allowed[key]
        for i, p in enumerate(group):
            d = np.linalg.norm(p.xyz - xyz)
            if d <= closest:
                closest, answer = d, (p, group[(i+1) % len(group)])
    return answer


def supports(votes, public):
    """Two owner- and exposure-distinct witnesses with a long spatial baseline."""
    def distinct(p, q):
        return (p.owner != q.owner and p.key != q.key
                and np.linalg.norm(public[p.key].eye-public[q.key].eye) >= 3.
                and np.linalg.norm(p.xyz[:2]-q.xyz[:2]) >= 3.)
    return any(distinct(p, u) and distinct(q, v)
               for (p, q), (u, v) in combinations(votes, 2))


def choose(left, right):
    # Neither is the explicit null decision. Both is unresolved, never a rank tie-break.
    return int(right) if left != right else None


def verify(plan, public, private, allowed, counts):
    votes = {name: [[], []] for name in CHECKS}
    for p, probes in plan:
        for i, (xyz, views) in enumerate(probes):
            counts['inside'] += bool(views)
            answer = response(xyz, views, private, allowed)
            if answer is None:
                continue
            q, rotated = answer
            counts['responses'] += 1
            counts['rotatable'] += q is not rotated
            votes['geometry'][i].append((p, q))
            for name in CHECKS[1:]:
                kind = name.split('_')[0]
                other = rotated if name.endswith('_shuffled') else q
                code = unit(getattr(other, kind).astype(np.float16).astype(np.float32))
                if getattr(p, kind) @ code >= .8:
                    votes[name][i].append((p, q))
    result = {}
    for name, pair in votes.items():
        hits = [supports(side, public) for side in pair]
        counts['one_' + name] += sum(bool(side) for side in pair)
        counts['two_' + name] += sum(len(side) >= 2 for side in pair)
        counts['independent_' + name] += sum(hits)
        counts['both_' + name] += all(hits)
        result[name] = choose(*hits)
    return result


def predict(job, folder):
    bank = Bank(job)
    rows, ids = models(folder, bank, 'flat')
    public, private, tracks = archive(job, bank)
    counters = {order: Counter() for order in ORDERS}
    sealed = []
    for name, b, fits in contests(bank, rows, ids):
        src = bank.centres[b]['name']
        target_ids = set(np.concatenate([f.U for f in fits]))
        source_ids = set(np.concatenate([f.V for f in fits]))
        def nearby(owner, anchor, used):
            return held_out(bank.runs[owner]['centres'], bank.centres[anchor],
                            tracks[owner], used)
        cameras = [nearby(name, f.a, target_ids) for f in fits]
        source = separate([p for k in nearby(src, b, source_ids) for p in private[k].rows],
                          tracks[src], source_ids)
        allowed = {k: separate(private[k].rows, tracks[name], target_ids)
                   for k in set().union(*cameras)}
        decisions = {'force_top': 0}
        for order, counts in counters.items():
            plan = schedule(source, cameras, [f.motion for f in fits], public, order)
            counts['probes'] += len(plan)
            counts['at_least_two'] += len(plan) >= 2
            result = verify(plan, public, private, allowed, counts)
            decisions.update({order + '_' + k: v for k, v in result.items()})
        sealed.append(([(f.a, b, f.T) for f in fits], decisions))
    return sealed, dict(proposals=len(rows), centres=len(public), hypotheses=len(sealed)*2,
                        unique_queries=len({(bank.centres[bank.keys[i][0]]['name'],
                                             bank.keys[i][1]) for i in rows}),
                        pairs=len(bank.keys), input_hashes={**bank.hashes,
                        'flat.npz': file_hash(folder / 'flat.npz'),
                        **{name: file_hash(job/'data'/name/'features.json') for name in bank.runs}},
                        traffic=counters,
                        decision_sha256=sha256(dumps(sealed).encode()).hexdigest())


def score(sealed, ev):
    totals = Counter()
    results = defaultdict(Counter)
    verdicts = defaultdict(dict)
    drives = set()
    for i, (pair, decisions) in enumerate(sealed):
        status = [bool(ev.judge(a, b, T)['ok']) if a in ev.known and b in ev.known else None
                  for a, b, T in pair]
        totals['contests'] += 1
        drives.add(tuple(ev.routes[k] for k in pair[0][:2]))
        if None in status:
            totals['partial_or_unknown'] += 1
        else:
            totals[{(False, False): 'neither', (True, False): 'first_only',
                    (False, True): 'second_only', (True, True): 'both'}[tuple(status)]] += 1
        for name, chosen in decisions.items():
            r = results[name]
            verdicts[name][i] = None if chosen is None else status[chosen]
            if chosen is None:
                r['abstain'] += 1
                continue
            correctness = status[chosen]
            r['unknown' if correctness is None else 'correct' if correctness else 'wrong'] += 1
            r['promoted_second'] += chosen == 1
            r['rescued'] += chosen == 1 and status == [False, True]
            r['overrode_correct'] += chosen == 1 and status == [True, False]
            r['false_on_neither'] += status == [False, False]
    totals['drive_pairs'] = len(drives)
    paired = {}
    for arm, completed in verdicts.items():
        if arm == 'force_top':
            continue
        order, check = arm.split('_', 1)
        for control in ({'passive_' + check, order + '_geometry'} - {arm}) & verdicts.keys():
            baseline = verdicts[control]
            paired[arm + '_vs_' + control] = dict(
                gained=sum(v is True and baseline[q] is not True for q, v in completed.items()),
                lost=sum(v is not True and baseline[q] is True for q, v in completed.items()))
    return dict(pool=totals, decisions=results, paired=dict(sorted(paired.items())),
                payload=dict(slots=SLOTS, hypotheses=2, request_bytes=32,
                             reply_bytes=32 + 2*(384+512),
                             incremental_per_contest=2*SLOTS*(64 + 2*(384+512))))


def main(job, folder, labels, out, check=False):
    from full_score import Evaluation
    sealed, inputs = predict(job, folder)
    print('Sealed:', inputs['decision_sha256'], flush=True)
    ev = Evaluation(job/'data', labels, job/'results'/'pairs.json')
    result = score(sealed, ev)
    report = dict(**inputs, **result)
    if check:
        if dumps(report) + '\n' != out.read_text():
            raise ValueError('Replay changed')
        print('Reproduced aggregate, controls and blind decision digest')
    else:
        print(json.dumps(result, indent=2))
        write(out, report)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ('job', 'folder', 'labels', 'out'):
        parser.add_argument(argument, type=Path)
    parser.add_argument('--check', action='store_true', help='Compare to existing output')
    main(**vars(parser.parse_args()))

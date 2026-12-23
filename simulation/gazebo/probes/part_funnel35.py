"""E35: retrospective object coverage at E34's fixed G camera pairs.

One opportunity per common label per directed placement, not per patch.
Maze labels are physical instances (including a separate architecture stratum).
Replica labels are categories only. No object denominator for Aria or twins.
No inference about raw detector masks, missed detections or persistent IDs.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

import assignment_audit34 as audit
import collab_scene_pipeline as packets
from collab_landmarks30 import _squared
import object_truth
import part_audit31 as old


REPORT = old.sim.GAZEBO / 'baselines/object-guided-assignment-20261217/audit.json'
NAMES = [k for k in old.SCENES if old.cohort(k) in ('maze', 'replica')]
AREAS = {'eight_pixels': 0., 'visible': .00075, 'prominent': .005}
LOCAL = ('sample', 'interior', 'eight', 'dominant', 'native', 'eligible')
STAGES = ('visible', *LOCAL, 'compact', 'center', 'overlap', 'affinity',
          'assigned', 'vote', 'score', 'reinforced')


def ids(objects):
    return [] if objects is None else [p['local_id'] for p in objects.parts]


def features(view, peer):
    """Keep local handles outside the wire format; inspect the actual codec."""
    local = audit.matcher.query(view).objects
    remote = None
    if peer:
        decoded = packets.unpack(*packets.pack(view))
        handles = [str(p['local_id']) for p in view['surfaces']
                   if any(packets._nodes(dict(surfaces=[p])))]
        for key, patch in zip(handles, decoded['surfaces'], strict=True):
            patch['local_id'] = key
        remote = audit.matcher.describe(decoded).objects
        compact = [] if local is None else [
            k for k, s in zip(ids(local), local.scale, strict=True) if s == 1.]
        if ids(remote) != compact:
            raise ValueError('Different compact packet membership')
    return local, remote


def candidates(a, b, T):
    """Reconstruct E31's pre-assignment candidates, including rejected edges."""
    if a is None or b is None:
        return {}
    R, t = T[:3, :3].T, T[:3, 3]
    gap = _squared((a.centers @ R + t)[:, None] - b.centers)
    radius = np.minimum(.55, a.radius[:, None] + b.radius)
    i, j = np.nonzero(gap < (.10 + .6 * radius)**2)
    if not len(i):
        return {}
    x, y = a.points[i] @ R + t, b.points[j]
    d2 = _squared(x)[:, :, None] + _squared(y)[:, None, :] - 2 * (x @ y.transpose(0, 2, 1))
    scale = .055 + .15 * radius[i, j]
    sx = np.maximum(0., 1 - d2.min(2) / (2 * scale[:, None]**2)).mean(1)
    sy = np.maximum(0., 1 - d2.min(1) / (2 * scale[:, None]**2)).mean(1)
    appearance = 1 / (1 + _squared((a.color[i] - b.color[j]) / [.30, .30, .70]))
    affinity = np.sqrt(sx * sy) * appearance * np.sqrt(a.weight[i] * b.weight[j])
    return dict(zip(zip(i, j), affinity, strict=True))


def evidence(c, a, b, T):
    """Match the sealed N control before opening any labels for this scene."""
    r = audit.matcher.correspond(a, b, T, 'N')
    x, y = ids(a), ids(b)
    edges = [(p.i, p.j) for p in r.pairs]
    if (c['rows']['N'] != [[x[i], y[j]] for i, j in edges]
            or c['affinity']['N'] != [p.affinity for p in r.pairs]
            or c['votes']['N'] != [p.vote for p in r.pairs] or c['score']['N'] != r.score):
        raise ValueError('E34 N prediction changed')
    weights = candidates(a, b, T)
    if any(weights[p.i, p.j] != p.affinity for p in r.pairs):
        raise ValueError('Different reconstructed affinity')
    positive = {e for e, p in zip(edges, r.pairs) if p.vote > 0}
    peak = max((p.vote for p in r.pairs), default=0.)
    strong = {e for e, p in zip(edges, r.pairs) if p.vote == peak and p.vote > 0}
    reinforced = {e for e, row in zip(edges, r.agreement) if row.any()}
    groups = dict(center=weights, overlap={e for e, w in weights.items() if w > 0},
                  affinity={e for e, w in weights.items() if w >= .09}, assigned=edges,
                  vote=positive, score=strong | reinforced, reinforced=reinforced)
    return {k: {(x[i], y[j]) for i, j in pairs} for k, pairs in groups.items()}


def samples(frame, points, image):
    """Depth-consistent samples, then the stricter E31 five-pixel interior."""
    p = np.asarray(points, dtype=np.float64)
    p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > .12) & (p[:, 2] <= 12.)]
    xyz = p @ frame['K'].T
    u, v = np.rint(xyz[:, :2] / xyz[:, 2:]).astype(int).T
    h, w = image.shape
    inside = (u >= 0) & (v >= 0) & (u < w) & (v < h)
    p, u, v = p[inside], u[inside], v[inside]
    hit = abs(frame['depth'][v, u] - p[:, 2]) < .05
    valid, near, far, _ = old._sample(frame, p)
    keep = valid & (np.maximum(abs(near - p[:, 2]), abs(far - p[:, 2])) < .05)
    flat = v * w + u
    return tuple(image.ravel()[np.unique(flat[mask])] for mask in (hit, keep))


def support(frame, image, local, remote):
    """Describe retained measurements, never infer missing full masks."""
    known, stages = {}, {k: set() for k in (*LOCAL, 'compact')}
    stages['excluded'] = defaultdict(set)
    for p in frame['parts']:
        if p['id'] in known:
            raise ValueError('Ambiguous part')
        raw, interior = samples(frame, p['points'], image)
        stages['sample'].update(map(int, raw[raw > 0]))
        counts = Counter(map(int, interior[interior > 0]))
        stages['interior'].update(counts)
        stages['eight'].update(k for k, n in counts.items() if n >= 8)
        label = known[p['id']] = old.dominant(interior)
        if label:
            stages['dominant'].add(label)
            owner = str(p['owner'])
            if owner.startswith(('mask:', 'floor:', 'wall:')):
                stages['excluded'][label].add(owner.split(':')[0])
            else:
                stages['native'].add(label)
    for key, features in (('eligible', local), ('compact', remote)):
        stages[key].update(known[k] for k in ids(features) if known[k])
    area = np.bincount(image[image > 0])
    visible = {key: set(np.flatnonzero(area >= max(8, fraction * image.size)))
               for key, fraction in AREAS.items()}
    return visible, stages, known


def funnel(left, right, edges):
    """At least one same-label edge must itself pass each pairwise gate."""
    _, a, x = left
    _, b, y = right
    stages = {k: a[k] & b[k] for k in LOCAL}
    stages['compact'] = a['eligible'] & b['compact']
    for key, pairs in edges.items():
        stages[key] = {x[i] for i, j in pairs if x[i] and x[i] == y[j]}
    for first, second in zip(STAGES[1:], STAGES[2:]):
        if not stages[second] <= stages[first]:
            raise ValueError('Non-nested funnel: ' + second)
    return stages


def opportunities(name, instances, left, right, edges):
    stages = funnel(left, right, edges)
    for threshold in AREAS:
        visible = left[0][threshold] & right[0][threshold]
        if threshold == 'eight_pixels' and not stages['dominant'] <= visible:
            raise ValueError('Insufficient reference pixels for dominant label')
        for label in visible:
            kind = ('category' if not instances else 'architecture'
                    if instances[label].startswith('architecture/') else 'object')
            passed = ['visible'] + [k for k in STAGES[1:] if label in stages[k]]
            # First loss is per label, not per rejected proposal.
            loss = None
            if len(passed) < len(STAGES):
                loss = STAGES[len(passed)]
                if loss in LOCAL:
                    loss += '.' + ('peer' if label in left[1][loss] else
                                   'query' if label in right[1][loss] else 'both')
                if loss.startswith('native.'):
                    # Classify only the side(s) missing a native representative.
                    excluded = set()
                    for _, local, _ in (left, right):
                        if label not in local['native']:
                            excluded.update(local['excluded'][label])
                    loss += ':' + '+'.join(sorted(excluded))
            yield (name, threshold, kind, instances.get(label, int(label)), passed, loss)


def summarize(rows):
    counts, ids_seen, losses = Counter(), defaultdict(set), Counter()
    excluded = Counter()
    for name, _, _, label, passed, loss in rows:
        counts.update(passed)
        for k in passed:
            ids_seen[k].add((name, label))
        if loss:
            stage, _, reason = loss.partition(':')
            losses[stage] += 1
            if reason:
                excluded[reason] += 1
    return dict(counts={k: counts[k] for k in STAGES},
                distinct_by_recording={k: len(ids_seen[k]) for k in STAGES},
                first_loss=dict(losses), native_exclusions=dict(excluded))


def tables(rows, kinds):
    return {threshold: {kind: summarize(r for r in rows if r[1] == threshold and r[2] == kind)
                        for kind in kinds} for threshold in AREAS}


def physical_names(rows):
    """Pool repeated views of named maze objects, never of Replica categories."""
    names = defaultdict(Counter)
    for _, threshold, kind, label, passed, _ in rows:
        if threshold == 'visible' and kind == 'object':
            names[label].update(passed)
    return {name: {k: counts[k] for k in ('visible', 'dominant', 'native', 'compact', 'assigned')}
            for name, counts in names.items()}


def scene(args, name, digest, baseline):
    seal, _, tree_hash = audit.inputs(args, name)
    checks = old._read(args.output / 'audit34' / (name + '.json'), digest)['checks']
    if len(checks) != baseline['scenes'][name]['checks']:
        raise ValueError('Different camera inventory')
    root = audit.groups.folder(args, name)
    pred = {k: old._read(root / (k + '.json'), seal['hashes'][k]) for k in ('G', 'S', 'CL')}
    trees = old._read(args.groups / name / 'trees.json', tree_hash)
    frames = old.load_scene(name, args.indoor, old.sim.RUNTIME, receipt=seal['inputs'])
    plan = old.Proposals(frames, pred)
    hosts = {f['id']: f for f in frames}
    peers = {c['t'] for c in checks}
    wanted = peers | {c['q'] for c in checks}
    prepared = {k: features(audit.groups.con.apply(old._raw(hosts[k]), trees[k], 'O'), k in peers)
                for k in wanted}
    edges = []
    for c in checks:
        q, t = c['q'], c['t']
        trace = plan.trace(q, t)
        if trace['reason'] != 'ranked':
            raise ValueError('Different search pose')
        T = np.linalg.inv(hosts[t]['local']) @ (trace['placement'] @ hosts[q]['local'])
        edges.append(evidence(c, prepared[q][0], prepared[t][1], T))

    labels = old._read(args.output / 'labels34.json', baseline['labels'])
    if labels['seal'] != baseline['seal']:
        raise ValueError('Different E34 labels')
    previous = labels['recordings'][name]
    bound = {c[end] for c in previous if c['rows'] for end in ('q', 't')}
    instances = {}
    if name in old.MAZE:
        sdf = old.sim.RUNTIME / name / 'world/crossmaps_lab.sdf'
        instances = object_truth.ObjectTruth.from_sdf(sdf, physical_surfaces=True).instances
    hashes, views = {}, {}
    with ExitStack() as stack:
        _, label_map, meta = old.judge_inputs(name, frames, seal['inputs'], args.archives, stack)
        for frame in frames:
            k = frame['id']
            if k in wanted:
                image = label_map(frame)
                hashes[k] = sha256(image.tobytes()).hexdigest()
                views[k] = support(frame, image, *prepared[k])
    meta['maps'] = sha256(old._encode({k: hashes[k] for k in bound})).hexdigest()
    if meta != baseline['references'][name]:
        raise ValueError('Different reference maps')
    rows = []
    for c, prior, pairs in zip(checks, previous, edges, strict=True):
        q, t = c['q'], c['t']
        if (q, t) != (prior['q'], prior['t']):
            raise ValueError('Different E34 camera pair')
        left, right = views[q], views[t]
        for r in prior['rows']:
            if old.agreement(left[2][r['a']], right[2][r['b']]) != r['label']:
                raise ValueError('Different part label')
        rows.extend(opportunities(name, instances, left, right, pairs))
    control = baseline['scenes'][name]['fixed']['N']
    permissive = summarize(r for r in rows if r[1] == 'eight_pixels')
    if (permissive['counts']['assigned'] != control['ids_per_check']
            or permissive['distinct_by_recording']['assigned'] != control['ids_per_scene']):
        raise ValueError('Different number of matched labels')
    print(name, len(checks), 'checks', permissive['counts'], flush=True)
    return rows, dict(checks=len(checks), cameras=len(hashes),
                      maps=sha256(old._encode(hashes)).hexdigest(),
                      funnel=tables(rows, ('object', 'architecture') if instances else ('category',)))


def sources():
    return {p.name: old.sim.sha(p) for p in (Path(__file__), Path(packets.__file__), REPORT)}


def run(args):
    code = sources()
    baseline = old._read(REPORT)
    seal = old._read(args.output / 'audit34/seal.json', baseline['seal'])
    if seal != audit.inventory(args):
        raise ValueError('Different E34 evidence')
    rows, scenes = [], {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {k: pool.submit(scene, args, k, seal['recordings'][k], baseline) for k in NAMES}
        for name, job in jobs.items():
            records, scenes[name] = job.result()
            rows.extend(records)
    if seal != audit.inventory(args) or code != sources():
        raise ValueError('Changed files during scoring')
    return dict(baseline=baseline['seal'], hashes=code, min_pixels=8, fractions=AREAS,
                stages=STAGES, scenes=scenes, physical_names=physical_names(rows),
                cohorts=tables(rows, ('object', 'architecture', 'category')))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['score', 'check'])
    for field in ('indoor', 'runs', 'mazes', 'parts', 'groups', 'independent', 'output', 'dest'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--archives', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    data = run(args)
    path = args.dest / 'parts.json'
    if args.stage == 'check':
        if old._encode(data) != path.read_bytes():
            raise ValueError('Part funnel did not reproduce')
    else:
        old._write(path, data)

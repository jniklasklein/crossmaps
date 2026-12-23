"""E36 terminal identity audit. Never import this scorer during prediction.

Bind every prediction before loading references. Grade individual observed
parts; pooling a component first would hide a merge of neighbouring objects.
Repeated observations, unknown labels and unrepresented visible objects are
not independent successes. No claim about identities available online.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

import object_truth
import part_audit31 as old


BASE = old.sim.GAZEBO / 'baselines'
REFERENCES = BASE / 'object-guided-consolidation-20261217/audit.json'
PARENT = BASE / 'object-guided-assignment-20261217/scores.json'


def sources():
    return {str(p.relative_to(old.sim.GAZEBO)): old.sim.sha(p) for p in
            (Path(__file__).resolve(), REFERENCES, PARENT, Path(object_truth.__file__),
             Path(old.__file__), Path(old.sim.__file__))}


def inventory(args, names=None):
    import identity_replay36 as replay
    expected, code = replay.parents(args), replay.sources()
    recordings = {}
    for name in names or replay.NAMES:
        folder = args.output / name
        path = folder / 'seal.json'
        digest = old.sim.sha(path)
        seal = old._read(path, digest)
        source = old._read(args.assignment / name / 'seal.json', expected[name])
        arms = seal['hashes'] if names else replay.ARMS
        if not arms or not set(arms) <= set(replay.ARMS):
            raise ValueError('Different prediction arms')
        hashes = {arm: old.sim.sha(folder / (arm + '.json')) for arm in arms}
        if (seal['name'] != name or seal['code'] != code or seal['parent'] != expected[name]
                or seal['inputs'] != source['inputs'] or seal['hashes'] != hashes):
            raise ValueError('Different prediction inventory: ' + name)
        recordings[name] = digest
    return dict(code=code, recordings=recordings)


def validate(groups, robots, checks):
    """One full (camera, part) observation belongs to at most one identity."""
    seen, keys = set(), set()
    for g in groups:
        key = g['id']
        if not isinstance(key, str) or not key or key in keys:
            raise ValueError('Invalid or repeated entity ID')
        keys.add(key)
        if (not g['checks'] or any(type(n) is not int or not 1 <= n <= checks
                                  for n in [g['since'], *g['checks']])):
            raise ValueError('Unbound check number')
        agents = set()
        for m in g['members']:
            f, p = m['frame'], m['part']
            if f not in robots or robots[f] != m['robot'] or not isinstance(p, str):
                raise ValueError('Unbound part observation')
            if (f, p) in seen:
                raise ValueError('Repeated observation membership')
            seen.add((f, p))
            agents.add(m['robot'])
        if len(agents) < 2:
            raise ValueError('Not a shared identity')
    return seen


def references(args, name, frames, receipt, wanted):
    """Generate the E32 reference maps once per scene, not once per arm."""
    cohort = old.cohort(name)
    labels, visible, hashes = {}, {}, {}
    with ExitStack() as stack:
        instances = {}
        if cohort in ('maze', 'replica'):
            _, render, meta = old.judge_inputs(name, frames, receipt, args.archives, stack)
            if cohort == 'maze':
                path = old.sim.RUNTIME / name / 'world/crossmaps_lab.sdf'
                instances = object_truth.ObjectTruth.from_sdf(path, physical_surfaces=True).instances
        else:
            render, meta = lambda f: None, {}
        needed = defaultdict(set)
        for f, p in wanted:
            needed[f].add(p)
        for frame in frames:
            f = frame['id']
            image = render(frame)
            if image is not None:
                hashes[f] = sha256(image.tobytes()).hexdigest()
            if instances:
                counts = np.bincount(image[image > 0])
                visible[f] = {instances[n] for n in np.flatnonzero(
                    counts >= max(8, image.size * .00075))}
            if not needed[f]:
                continue
            for part in frame['parts']:
                p = part['id']
                if p not in needed[f]:
                    continue
                if (f, p) in labels:
                    raise ValueError('Ambiguous part')
                label = None
                if image is not None:
                    interior, _ = old.dense_points(frame, part['points'])
                    if len(interior) >= 8:
                        raw = old.project(interior, frame['K'], image)
                        if raw:
                            label = instances[raw] if instances else 'class:' + str(raw)
                labels[f, p] = label
    if labels.keys() != wanted:
        raise ValueError('Missing source evidence')
    if hashes:
        meta['maps'] = sha256(old._encode(hashes)).hexdigest()
        if meta != old._read(REFERENCES)['references'][name]:
            raise ValueError('Different E32 reference maps: ' + name)
    return labels, visible


def physical(robots, visible, supported, pure):
    """Count GT views and names, not the number of segments covering them."""
    seen = defaultdict(set)
    for f, names in visible.items():
        for name in names:
            seen[name].add(robots[f])
    by_name = {}
    summary = {}
    for kind in ('object', 'architecture'):
        scope = {k for k, v in seen.items() if len(v) >= 2 and
                 k.startswith('architecture/') == (kind == 'architecture')}
        counts = Counter(jointly_visible=len(scope), represented_both=0, shared=0, repeated=0,
                         fragmented=0, multiple_pure=0, visible_views=0, represented_views=0,
                         shared_views=0, split_views=0, adjacent=0, adjacent_disjoint=0,
                         after_gap=0, after_gap_disjoint=0)
        agents, coverage = defaultdict(set), defaultdict(lambda: defaultdict(Counter))
        order, last = Counter(), {}
        for f, agent in robots.items():
            order[agent] += 1
            for name in visible[f] & scope:
                counts['visible_views'] += 1
                ids = supported.get((f, name))
                if not ids:
                    continue
                counts['represented_views'] += 1
                counts['split_views'] += int(len(ids) > 1)
                agents[name].add(agent)
                for key in ids:
                    coverage[name][key][agent] += 1
                if (agent, name) in last:
                    prev, prior_ids = last[agent, name]
                    gap = 'adjacent' if prev + 1 == order[agent] else 'after_gap'
                    counts[gap] += 1
                    counts[gap + '_disjoint'] += int(ids.isdisjoint(prior_ids))
                last[agent, name] = order[agent], ids
        clean = {}
        for name in scope:
            candidates = coverage[name]
            clean[name] = {k for k, a in candidates.items() if k in pure and len(a) >= 2}
            repeat = {k for k in clean[name] if sum(n >= 2 for n in candidates[k].values()) >= 2}
            row = dict(jointly_visible=1, represented_both=int(len(agents[name]) >= 2),
                       shared=int(bool(clean[name])), repeated=int(bool(repeat)),
                       fragmented=int(len(candidates) > 1), multiple_pure=int(len(clean[name]) > 1))
            counts.update({k: v for k, v in row.items() if k != 'jointly_visible'})
            by_name[name] = row
        counts['shared_views'] = sum(
            not supported.get((f, n), set()).isdisjoint(clean[n])
            for f, names in visible.items() for n in names & scope)
        summary[kind] = dict(counts)
    return summary, by_name


def grade(groups, robots, labels, visible):
    """Any two known names within an ID expose a collision, including local ones."""
    counts = Counter(emitted=len(groups), members=0, unknown_members=0, unresolved=0,
                     agree=0, agree_all_members_known=0, conflict=0, cross_conflict=0,
                     same_frame_conflict=0, repeated_conflict=0)
    details, pairs, supported, pure = [], Counter(), defaultdict(set), set()
    for g in groups:
        key = g['id']
        examples, names, per_frame = {}, defaultdict(set), defaultdict(set)
        unknown = 0
        for m in g['members']:
            f = m['frame']
            label = labels[f, m['part']]
            if label is None:
                unknown += 1
                continue
            names[label].add(f)
            per_frame[f].add(label)
            supported[f, label].add(key)
            examples.setdefault((label, robots[f]), m)
        counts['members'] += len(g['members'])
        counts['unknown_members'] += unknown
        sources = {robots[f] for f in per_frame}
        if len(names) >= 2:
            counts['conflict'] += 1
            counts['cross_conflict'] += int(len(sources) >= 2)
            counts['same_frame_conflict'] += int(any(len(v) > 1 for v in per_frame.values()))
            counts['repeated_conflict'] += int(sum(len(v) >= 2 for v in names.values()) >= 2)
            for a, b in combinations(sorted(names), 2):
                pairs[a + ' | ' + b] += 1
            details.append(dict(id=key, since=g['since'], unknown_members=unknown,
                                same_frame=sorted(f for f, v in per_frame.items() if len(v) > 1),
                                support=[dict(label=k, robot=r, frames=sum(robots[f] == r for f in names[k]),
                                              frame=m['frame'], part=m['part'])
                                         for (k, r), m in sorted(examples.items())]))
        elif len(sources) >= 2:
            counts['agree'] += 1
            counts['agree_all_members_known'] += int(not unknown)
            pure.add(key)
        else:
            counts['unresolved'] += 1
    result = dict(identities=dict(counts), conflicts=dict(pairs))
    if visible:
        result['coverage'], result['names'] = physical(robots, visible, supported, pure)
    return result, details


def scene(args, name, digest):
    root = args.output / name
    seal = old._read(root / 'seal.json', digest)
    receipt = seal['inputs']
    frames = old.load_scene(name, args.indoor, old.sim.RUNTIME, receipt=receipt)
    robots = {f['id']: f['robot'] for f in frames}
    previous = old._read(PARENT)['results'][name]
    if previous['seal'] != seal['parent']:
        raise ValueError('Different E34 recording')
    methods = ('control', 'seeded', 'unilateral', 'entities', 'memory')
    rosters, wanted = {}, set()
    for arm, expected in seal['hashes'].items():
        sequence = old._read(root / (arm + '.json'), expected)
        rosters[arm] = {m: sequence[m] for m in methods}
        for groups in rosters[arm].values():
            wanted.update(validate(groups, robots, previous['arms'][arm]['checks']))
    labels, visible = references(args, name, frames, receipt, wanted)
    scores, examples = {}, {}
    for arm, variants in rosters.items():
        scores[arm], examples[arm] = {}, {}
        for method, groups in variants.items():
            result, conflicts = grade(groups, robots, labels, visible)
            scores[arm][method] = result
            examples[arm][method] = conflicts
    print(name, len(frames), 'frames,', len(wanted), 'member observations', flush=True)
    return scores, examples


def add(summary, result):
    """Pool counts, never pool ID namespaces or collapse across drives."""
    for k, v in result.items():
        if isinstance(v, dict):
            add(summary.setdefault(k, {}), v)
        else:
            summary[k] = summary.get(k, 0) + v


def score(args):
    code = sources()
    path = args.output / 'seal.json'
    digest = old.sim.sha(path)
    seal = old._read(path, digest)
    if inventory(args) != seal:
        raise ValueError('Changed prediction inventory')
    scenes, cohorts, conflicts = {}, {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {k: pool.submit(scene, args, k, v) for k, v in seal['recordings'].items()}
        for name, job in jobs.items():
            scenes[name], conflicts[name] = job.result()
            add(cohorts.setdefault(old.cohort(name), {}), scenes[name])
    if inventory(args) != seal or old.sim.sha(path) != digest or code != sources():
        raise ValueError('Changed evidence or code during scoring')
    details = dict(seal=digest, scenes=conflicts)
    report = dict(seal=digest, code=code, scenes=scenes, cohorts=cohorts,
                  conflicts=sha256(old._encode(details)).hexdigest())
    return {'scores.json': report, 'conflicts.json': details}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['seal', 'score', 'check', 'smoke'])
    for field in ('indoor', 'groups', 'independent', 'assignment', 'output'):
        parser.add_argument(field, type=Path)
    parser.add_argument('--archives', type=Path)
    parser.add_argument('--scene', choices=old.SCENES)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if bool(args.scene) != (args.stage == 'smoke'):
        parser.error('Specify --scene for smoke only')
    if args.stage == 'seal':
        old._write(args.output / 'seal.json', inventory(args))
        return
    if not args.archives and (not args.scene or old.cohort(args.scene) == 'replica'):
        parser.error('Supply Replica ZIP directory via --archives')
    if args.stage == 'smoke':
        seal = inventory(args, [args.scene])
        trial, _ = scene(args, args.scene, seal['recordings'][args.scene])
        print(json.dumps(trial.get('N', next(iter(trial.values()))), sort_keys=True))
        return
    for name, result in score(args).items():
        path = args.output / name
        if args.stage == 'check':
            if old._encode(result) != path.read_bytes():
                raise ValueError('Changed ' + name)
        else:
            old._write(path, result)


if __name__ == '__main__':
    main()

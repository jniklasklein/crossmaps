"""Where do repeatably named source IDs stop becoming published shared IDs?

Scoring only. Use immutable, actually published camera memberships at each
capture, not a reconstruction from the terminal graph. Unknown/mixed capture
votes stay in the local purity denominator. No labels enter the mapper.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from score_entities import BACKGROUND, load_cohort
from score_scene_graph import node_names, observation_votes, validated_scene_history


def trusted(votes):
    label, n = votes.most_common(1)[0]
    return label if label not in (None, BACKGROUND) and n >= 2 and n >= .8*sum(votes.values()) else None


def object_proof_stages(backend):
    """Observe the actual bounded object matcher; do not pre-select named pairs.

    Stage sets need not describe the ordinary, compact or structural routes.
    Record pairs rather than features/images; never change the competition set.
    """
    from itertools import combinations, product
    from unittest.mock import patch
    import collab_object_certificates as cert
    entries = backend._entity_evidence()
    pool = {u:e for u,e in entries.items() if not e['local_id'].startswith(('floor:', 'wall:', 'mask:part:'))}
    stages = {k:set() for k in ('both_in_matcher','two_measured_captures_each','coarse_geometry_and_appearance',
               'scheduled','reciprocal_depth_color','independent_strong_views','certificate')}
    schedule, compare = cert._budgeted_pairs, cert._matches
    matches = defaultdict(list)

    def trace_schedule(captures, entities, budget):
        for u,v in combinations(sorted(entities),2):
            if (entities[u]['robot_id'] == entities[v]['robot_id'] or
                    entities[u]['feature_space_id'] != entities[v]['feature_space_id']): continue
            stages['both_in_matcher'].add((u,v))
            a,b = (captures.get(x, ()) for x in (u,v))
            if min(len({o['frame']['stamp_ns'] for o in rows}) for rows in (a,b)) < 2: continue
            stages['two_measured_captures_each'].add((u,v))
            if any(cert._pair_inputs(l,r) is not None for l,r in product(a,b)):
                stages['coarse_geometry_and_appearance'].add((u,v))
        yield from schedule(captures, entities, budget)

    def trace_match(a,b):
        key = (a['uid'], b['uid'])
        stages['scheduled'].add(key)
        w = compare(a,b)
        if w is not None: matches[key].append(w)
        return w

    with patch.object(cert, '_budgeted_pairs', trace_schedule), patch.object(cert, '_matches', trace_match):
        proofs = cert.object_certificates(backend,pool)
    stages['reciprocal_depth_color'] = set(matches)
    stages['independent_strong_views'] = {key for key,ws in matches.items()
        if cert._independent_witness(sorted(ws,key=lambda w:(-w['score'],w['frames'])), backend)}
    stages['certificate'] = {tuple(p['members']) for p in proofs}
    return stages


def explain_misses(result, measured, stages):
    histories = defaultdict(Counter)
    for row in measured.values():
        for u,n in row.items(): histories[u][n] += 1
    names = {u:trusted(v) for u,v in histories.items()}
    missed = {n:'no_pair_in_object_matcher' for n,row in result['objects'].items()
        if row['final_state']=='both_local' and not n.startswith('architecture/')}
    for stage, pairs in stages.items():
        for u,v in pairs:
            name=names.get(u)
            if name in missed and names.get(v)==name: missed[name]=stage
    return dict(scope='Furnishings with repeatably named owners on both rovers but no common published ID at cutoff. Furthest stage reached by any same-name pair in an object RGB-D-only replay at frozen estimated poses; not proof of an online rejection reason.',
                furthest_stage_counts=dict(sorted(Counter(missed.values()).items())), furthest_stage=missed)


def conversion(order, robots, visible, measured, steps):
    """Direct measured owners only; attributed owner != dense whole-mask purity."""
    sources = sorted(set(robots.values()))
    if len(sources) != 2 or [s[0] for s in steps] != order or len(order) != len(set(order)):
        raise ValueError('Need two rovers and exactly one ordered ledger step per capture')
    votes, owner_source, published = defaultdict(Counter), {}, {}
    seen = {r:set() for r in sources}
    events = defaultdict(dict)
    last = {}
    for i, (fid, changes) in enumerate(steps, start=1):
        source = robots[fid]
        seen[source].update(visible[source][fid])
        for owner, name in measured.get(fid, {}).items():
            if owner_source.setdefault(owner, source) != source:
                raise ValueError('Source owner must be scoped to its session')
            votes[owner][name] += 1
        for owner, group in changes:
            if group is None:
                del published[owner]
            else:
                published[owner] = group
        named = {u:n for u,v in votes.items() if (n:=trusted(v)) is not None}
        owners, labels = defaultdict(set), defaultdict(set)
        for u, n in named.items():
            owners[owner_source[u],n].add(u)
            if u in published: labels[published[u]].add(n)
        for name in sorted(set.intersection(*seen.values())-{BACKGROUND}):
            sides = [owners[r,name] for r in sources]
            gids = [{published[u] for u in side if u in published} for side in sides]
            common = set.intersection(*gids)
            clean = sorted(g for g in common if labels[g] == {name})
            state = ('shared' if clean else 'conflicting_group' if common else
                     'both_local' if all(sides) else 'one_local' if any(sides) else 'neither_local')
            row = events[name]
            if all(sides): row.setdefault('first_both_local', i)
            if clean: row.setdefault('first_shared', i)
            if last.get(name) == 'shared' and state in ('both_local', 'conflicting_group'):
                row['losses_while_both_local'] = row.get('losses_while_both_local', 0) + 1
            row.update(final_state=state, final_owners=[len(x) for x in sides],
                       final_shared_ids=clean)
            last[name] = state
    states = Counter(r['final_state'] for r in events.values())
    return dict(captures=len(order), jointly_visible=len(events), final_states=dict(sorted(states.items())),
                ever_both_local=sum('first_both_local' in r for r in events.values()),
                ever_shared=sum('first_shared' in r for r in events.values()),
                losses_while_both_local=sum(r.get('losses_while_both_local', 0) for r in events.values()),
                objects=dict(sorted(events.items())))


def evaluate(path):
    from replay_part_links import load_inputs
    from collab_replay_cutoff import NAME, LIMIT
    path = path.resolve()
    backend, frames, _ = load_inputs(path)
    order = [f['id'] for f in frames]
    robots = {f['id']:f['robot_id'] for f in frames}
    frozen = json.loads((path/'probe-keyframe-truth.json').read_bytes())
    cutoff = path/NAME
    if cutoff.is_symlink() or cutoff.stat().st_size > LIMIT: raise ValueError('Invalid cutoff')
    data = cutoff.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != frozen['estimator_cutoff_sha256']: raise ValueError('Cutoff changed')
    steps, error = validated_scene_history(json.loads(data), path.name, order)
    if steps is None: raise ValueError(f'No published camera ledger: {error}')
    # Blind estimator first, then open the independent object labels.
    stages = object_proof_stages(backend)
    cohort = load_cohort(path, physical_surfaces=True, include_point_votes=True)
    measured = {f:node_names(v) for f,v in observation_votes(cohort, frames).items()}
    result = conversion(order, robots, cohort['visibility'], measured, steps)
    return dict(run=path.name, cutoff_sha256=digest, publication='recorded_post_capture_scene_ledger',
                owner_judge='same source ID named in >=2 captures and >=80% of its capture votes incl unknown',
                **result, terminal_object_rgbd_replay=explain_misses(result, measured, stages))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    value = json.dumps(evaluate(args.run), indent=2, allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out: out.write(value)
    else:
        print(value, end='')

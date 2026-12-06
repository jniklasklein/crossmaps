"""Judge identity continuity and witnessed co-observations on an immutable maze route.

The graph builder never receives Gazebo names, visibility, true poses or votes.
The online score consumes actual post-capture owner decisions; the separate
terminal score asks what a graph built at the frozen cutoff can represent.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re
import tempfile

from score_entities import BACKGROUND, POLICY, SIM, classify, load_cohort, uid


MAX_WRONG_EXAMPLES = 8


def fraction(n, d):
    return round(n / d, 5) if d else None


def qualified_name(name):
    return name not in (None, BACKGROUND)


def observation_votes(cohort, frames):
    """Group sparse direct-owner support by immutable member and capture.

    Count at most one classified node observation per node per capture later.
    Never substitute a late inferred membership for a raw capture assignment.
    """
    from collab_scene_graph import _support
    measured = {(f['id'], str(surface['local_id'])) for f in frames for surface in f['surfaces']
                if _support(surface) is not None}
    out = defaultdict(dict)
    for row in cohort['rows']:
        if row['raw_eid'] is None:
            continue
        frame, sid = row['frame'], row['raw_sid']
        v, n = cohort['point_votes'][frame, sid]
        if (frame,sid) not in measured:
            continue
        member = uid('entity', row['robot'], row['session'], str(row['raw_eid']))
        record = out[frame].setdefault(member, [Counter(), 0])
        record[0].update(v)
        record[1] += n
    return out


def node_names(samples, member_to_node=None):
    # Multiple direct owners can later belong to one node. Classify only after
    # pooling, so a heterogeneous same-frame node cannot vote itself pure.
    pools = {}
    for member, (votes, total) in samples.items():
        node = member if member_to_node is None else member_to_node.get(member)
        if node is None:
            continue
        row = pools.setdefault(node, [Counter(), 0])
        row[0].update(votes)
        row[1] += total
    return {node: classify(v, n)[0] for node, (v, n) in pools.items()}


def continuity(observations):
    """Input: (session, visible names, {node: measured name}) in source order.

    A switch is disjoint sets of supporting IDs on two successive owned
    observations of one physical instance. Count gaps separately, and report
    simultaneous fragmentation so a split cannot masquerade as stable.
    """
    saved, counts = {}, Counter()
    by_target, by_node = defaultdict(set), defaultdict(Counter)
    for index, (session, visible, names) in enumerate(observations):
        support = defaultdict(set)
        for node, name in names.items():
            if qualified_name(name):
                by_node[session, node][name] += 1
                if name in visible:
                    support[name].add(node)
        for name in visible:
            counts['visible'] += 1
            ids = support[name]
            if not ids:
                continue
            key = (session, name)
            counts['owned'] += 1
            counts['split'] += len(ids) > 1
            by_target[key].update(ids)
            if key in saved:
                old_index, old_ids = saved[key]
                kind = 'adjacent' if old_index == index-1 else 'after_gap'
                counts[kind] += 1
                counts[kind + '_switches'] += ids.isdisjoint(old_ids)
            saved[key] = (index, ids)
    return dict(visible_instance_views=counts['visible'], named_owned_views=counts['owned'],
                owned_view_coverage=fraction(counts['owned'], counts['visible']),
                views_with_multiple_ids=counts['split'],
                owned_instances=len(by_target),
                instances_with_multiple_ids=sum(len(v) > 1 for v in by_target.values()),
                ids_with_named_support=len(by_node),
                ids_with_two_names_on_two_captures_each=sum(
                    sum(v >= 2 for v in c.values()) >= 2 for c in by_node.values()),
                adjacent_owned_transitions=counts['adjacent'], adjacent_disjoint_ids=counts['adjacent_switches'],
                reacquired_transitions=counts['after_gap'], reacquired_disjoint_ids=counts['after_gap_switches'])


def online_score(order, samples, visibility, sources, steps, *, raw_overrides=None, shared_overrides=None):
    raw = defaultdict(list)
    shared_views = defaultdict(Counter)
    witnesses = defaultdict(list)
    promoted = {}
    for index, fid in enumerate(order):
        robot, session = sources[fid]
        visible = visibility[robot][fid]
        frame_samples = samples.get(fid, {})
        raw[robot].append((session, visible, node_names(frame_samples,
            None if raw_overrides is None else raw_overrides[fid])))
        if steps is None:
            continue
        step_fid, changes = steps[index]
        if step_fid != fid:
            raise ValueError('Online ownership decision/capture ordering mismatch')
        for member, shared in changes:
            if shared is None:
                del promoted[member]
            else:
                promoted[member] = shared
        shared_names = defaultdict(set)
        for shared, name in node_names(frame_samples, promoted if shared_overrides is None else shared_overrides[fid]).items():
            if name in visible:
                shared_names[name].add(shared)
        for name in visible:
            key=(name,frozenset(shared_names[name]))
            shared_views[robot][key] += 1
            if key[1] and len(witnesses[robot,key]) < MAX_WRONG_EXAMPLES:
                witnesses[robot,key].append(fid)
    scores = {r: continuity(v) for r, v in sorted(raw.items())}
    if steps is None:
        return scores, None
    if len(steps) != len(order) or len(shared_views) != 2:
        raise ValueError('Expected exactly two source rovers and complete native decisions')
    left,right = sorted(shared_views)
    # Sorting gives reproducible bounded examples even if set iteration order
    # changes between graders. The counts still cover every eligible view pair.
    sort_key=lambda item: (item[0][0],tuple(sorted(item[0][1])))
    a,b=(sorted(shared_views[r].items(),key=sort_key) for r in (left,right))
    correct = predicted = eligible = 0
    examples=[]
    for (name1, ids1), n1 in a:
        for (name2, ids2), n2 in b:
            count = n1*n2
            same = name1 == name2
            eligible += count if same else 0
            if not ids1.isdisjoint(ids2):
                predicted += count
                correct += count if same else 0
                if not same and len(examples)<MAX_WRONG_EXAMPLES:
                    common=sorted(ids1&ids2)
                    for f in witnesses[left,(name1,ids1)]:
                        for g in witnesses[right,(name2,ids2)]:
                            examples.append(dict(
                                shared_ids=common[:MAX_WRONG_EXAMPLES],common_id_count=len(common),
                                source=dict(robot=left,session=sources[f][1],capture=f,truth_instance=name1),
                                target=dict(robot=right,session=sources[g][1],capture=g,truth_instance=name2)))
                            if len(examples)>=MAX_WRONG_EXAMPLES:break
                        if len(examples)>=MAX_WRONG_EXAMPLES:break
    return scores, dict(eligible_same_instance_cross_source_view_pairs=eligible,
                        confirmed_same_id_view_pairs=predicted, correct_view_pairs=correct,
                        precision=fraction(correct, predicted), recall=fraction(correct, eligible),
                        incorrect_view_pairs=predicted-correct,incorrect_examples=examples,
                        incorrect_examples_truncated=len(examples)<predicted-correct)


def paired_transition_audit(frames, samples, visibility, local_overrides):
    """Inspect paired transitions against precisely the same independently named views."""
    def role(name):
        if name.startswith('architecture/floor/'):return 'floor'
        if name.startswith('architecture/wall/'):return 'walls'
        return 'furnishings' if not name.startswith('architecture/') else 'other_architecture'
    by_role, atrium = defaultdict(Counter), defaultdict(Counter)
    index = Counter()
    previous = {}
    regressed, gained = [], []
    known_local = {}
    coverage_changed = Counter()
    for f in frames:
        fid, robot, session = f['id'], f['robot_id'], f['session_id']
        source = (robot, session)
        index[source] += 1
        for s in f['surfaces']:
            if s['entity_id'] is not None:
                raw = str(s['entity_id'])
                known_local[uid('entity',robot,session,raw)] = raw
        points = samples.get(fid,{})
        native = node_names(points)
        resolved = node_names(points,local_overrides[fid])
        for name in visibility[robot][fid]:
            raw_ids = {u for u,t in native.items() if t == name}
            graph_ids = {u for u,t in resolved.items() if t == name}
            if bool(raw_ids) != bool(graph_ids):
                coverage_changed['gained' if graph_ids else 'lost'] += 1
            # Both arms must classify the current observation; a missing old
            # target is an abstention, not a mislabeled ID switch.
            if not (raw_ids and graph_ids):
                continue
            key = source,name
            if key in previous:
                old_i, prev, prev_raw, prev_graph = previous[key]
                broke, broke_after = raw_ids.isdisjoint(prev_raw), graph_ids.isdisjoint(prev_graph)
                interval = 'adjacent' if old_i == index[source]-1 else 'after_gap'
                buckets = [by_role[role(name)]] + ([atrium[name]] if name.startswith('tile_atrium/') else [])
                for c in buckets:
                    c[interval+'_pairs'] += 1
                    c[interval+'_raw_disjoint'] += broke
                    c[interval+'_repaired_disjoint'] += broke_after
                if interval == 'adjacent' and broke != broke_after:
                    changes = []
                    for u in sorted(raw_ids & prev_raw):
                        old, new = local_overrides[prev][u], local_overrides[fid][u]
                        if old != new:
                            default = uid('global_entity',u)
                            reason = ('alias_activated' if old == default else
                                      'alias_withdrawn' if new == default else 'alias_replaced')
                            changes.append(dict(local_id=known_local[u],was_node=old,now_node=new,reason=reason))
                    row=dict(robot=robot,session=session,truth=name,previous_capture=prev,
                             current_capture=fid,changed_display_anchors=changes,
                             previous_local_ids=sorted(known_local[u] for u in prev_raw),
                             current_local_ids=sorted(known_local[u] for u in raw_ids))
                    (regressed if broke_after else gained).append(row)
            previous[key] = index[source],fid,raw_ids,graph_ids
    return dict(by_role={k:dict(v) for k,v in sorted(by_role.items())},atrium={k:dict(v) for k,v in sorted(atrium.items())},
                gained_adjacent=gained[:32],regressed_adjacent=regressed[:32],
                gained_adjacent_count=len(gained),regressed_adjacent_count=len(regressed),coverage_changed=dict(coverage_changed))


def vote_name(labels):
    known = sum(labels.values())
    if not known:
        return None
    label, count = labels.most_common(1)[0]
    return label if count >= 2 and count >= .7 * known and qualified_name(label) else None


def validated_scene_history(payload, run_id, order):
    """Distinct telemetry, not an alias for native history or terminal groups."""
    hist = payload.get('scene_owner_history')
    if (payload.get('run_id') != run_id or payload.get('schema') != 1
            or payload.get('kind') != 'terminal_estimator_geometry' or payload.get('manually_edited') is not False
            or set(payload.get('frames', ())) != set(order)):
        return None, 'capture_cohort_mismatch'
    if not isinstance(hist, dict) or hist.get('kind') != 'post_capture_scene_shared_owners_v1':
        return None, 'no_complete_scene_owner_history'
    steps = hist.get('steps')
    if (not isinstance(steps, list) or not 0 < len(steps) == len(order) <= 2048 or len(set(order)) != len(order)):
        return None, 'incomplete_scene_history'
    active = {}
    changes = 0
    for frame, step in zip(order, steps):
        if not isinstance(step, list) or len(step) != 2 or step[0] != frame or not isinstance(step[1], list):
            return None, 'reordered_or_malformed_scene_step'
        changes += len(step[1])
        if changes > 16384:
            return None, 'oversized_scene_history'
        seen = set()
        for row in step[1]:
            if not isinstance(row, list) or len(row) != 2:
                return None, 'invalid_scene_delta'
            u,v = row
            if (not isinstance(u,str) or not re.fullmatch('[0-9a-f]{20}', u) or u in seen
                    or (v is not None and (not isinstance(v,str) or not re.fullmatch('[0-9a-f]{20}',v)))
                    or active.get(u) == v):
                return None, 'invalid_scene_delta'
            seen.add(u)
            if v is None:
                del active[u]
            else:
                active[u] = v
    return steps, None


def prefix_repair(frames, steps):
    """Counterfactual *online* read model: production source proofs on each
    immutable prefix, applied only to the current camera's members. Future
    measurements cannot rename a prior observation. Uses real post-capture
    native owners; does not invent different historical cross-rover decisions.
    """
    from collab_floor_equivalence import FloorEquivalenceCache, floor_equivalences
    from collab_furnishing_aliases import FurnishingAliasCache, furnishing_aliases
    from collab_scene_graph import resolve_nodes, source_member, _support
    floor, furnishings = FloorEquivalenceCache(), FurnishingAliasCache()
    seen, members, owners = [], {}, {}
    local, shared = {}, {}
    for index, f in enumerate(frames):
        seen.append(f)
        current = set()
        for surface in f['surfaces']:
            obs = _support(surface)
            if obs:
                member = source_member(f['robot_id'], f['session_id'], obs[0])
                members[member['id']] = member
                current.add(member['id'])
        equiv = floor_equivalences(seen,cache=floor) + furnishing_aliases(seen,cache=furnishings)
        resolved, _, _, _ = resolve_nodes(members, [], {}, equiv)
        local[f['id']] = {u:resolved[u] for u in current}
        if steps is not None:
            fid, changes = steps[index]
            if fid != f['id']:
                raise ValueError('Ownership/capture order disagreement')
            for u,g in changes:
                if g is None: del owners[u]
                else: owners[u] = g
            by_id = defaultdict(list)
            for u,g in owners.items():
                by_id[g].append({'id':u})
            groups = [dict(id=g,members=us) for g,us in by_id.items()]
            resolved, direct, _, _ = resolve_nodes(members, groups, {}, equiv)
            # Only valid native, multi-source groups may have a shared owner;
            # local resolution cannot mint a newly shared ID.
            confirmed = set(direct.values())
            shared[f['id']] = {u:resolved[u] for u in current if resolved[u] in confirmed}
    return local, shared


def terminal_score(graph, order, samples, visibility, sources):
    """Name a node independently of the capture being tested (retrospective).

    An edge requires matching direct-owned evidence on >=2 retained witness
    captures. Both endpoint identities must have a 70% majority on >=2 OTHER
    classified captures; named visibility must independently contain both.
    """
    member_nodes, owner_sources, member_votes = {},{},defaultdict(Counter)
    for node in graph['nodes']:
        for member in node['members']:
            key = member['id']
            if key in member_nodes:
                raise ValueError('A source member belongs to two graph nodes')
            member_nodes[key] = node['id']
            owner_sources[key]=(member.get('robot_id'),member.get('session_id'))
    node_votes = defaultdict(Counter)
    by_source = defaultdict(lambda: defaultdict(Counter))
    scores = defaultdict(list)
    seen, frame_names = Counter(), {}
    collision_examples, conflicting_captures = [], set()
    for fid in order:
        robot, session = sources[fid]
        visible = visibility[robot][fid]
        seen.update(combinations(sorted(visible), 2))
        names = node_names(samples.get(fid, {}), member_nodes)
        votes_by_node=defaultdict(set)
        for member,label in node_names(samples.get(fid, {})).items():
            if label is None or member not in member_nodes: continue
            member_votes[member][label] += 1
            if qualified_name(label):
                votes_by_node[member_nodes[member]].add(label)
        for node,labels in votes_by_node.items():
            if len(labels)>1:
                conflicting_captures.add((fid,node))
                if len(collision_examples)<8:
                    collision_examples.append(dict(frame=fid, node=node, named_instances=sorted(labels)))
        scores[robot].append((session, visible, names))
        frame_names[fid] = names
        for node, label in names.items():
            if label is not None:
                node_votes[node][label] += 1
                by_source[node][robot][label] += 1

    eligible = {p for p, n in seen.items() if n >= 2}
    recovered = Counter()
    counts, nodes = Counter(), Counter()
    wrong_nodes=[]
    correct_targets = defaultdict(set)
    for node in graph['nodes']:
        if node['scope'] != 'shared':
            continue
        votes = by_source[node['id']]
        labels = [vote_name(votes[r]) for r in sorted(visibility)]
        if None in labels:
            nodes['unscored'] += 1
        elif len(set(labels)) == 1:
            nodes['correct'] += 1
            correct_targets[labels[0]].add(node['id'])
        else:
            nodes['wrong'] += 1
            if len(wrong_nodes)<MAX_WRONG_EXAMPLES:
                endpoints=[]
                for r,label in zip(sorted(visibility),labels):
                    found=[fid for fid in order if sources[fid][0]==r and frame_names[fid].get(node['id'])==label]
                    endpoints.append(dict(robot=r,truth_instance=label,witness_captures=found[:2],named_captures=len(found)))
                wrong_nodes.append(dict(shared_id=node['id'],endpoints=endpoints))
    for edge in graph['edges']:
        if edge['type'] != 'co_observed':
            continue
        a, b = edge['source'], edge['target']
        if a == b:
            raise ValueError('Graph contains a self co-observation')
        supported = Counter()
        contradicted = 0
        for fid in set(edge['witnesses']):
            if fid not in frame_names:
                raise ValueError('Production graph supplied a witness outside the frozen route')
            names = frame_names[fid]
            current = [names.get(a), names.get(b)]
            judged = []
            for n, current_name in zip((a, b), current):
                other = node_votes[n].copy()
                if current_name is not None:
                    other[current_name] -= 1
                judged.append(vote_name(other))
            if None in judged or any(x is None for x in current):
                continue
            if current != judged or judged[0] == judged[1]:
                contradicted += 1
                continue
            pair = tuple(sorted(judged))
            if set(pair) <= visibility[sources[fid][0]][fid]:
                supported[pair] += 1
        # A single supported example is not sufficient. Multiple names for
        # one edge or an independently contradicted witness is not a clean edge.
        if contradicted or len(supported) > 1:
            counts['contradicted'] += 1
        elif supported and max(supported.values()) >= 2:
            label_pair = next(iter(supported))
            recovered[label_pair] += 1
            counts['supported'] += 1
        else:
            counts['unscored'] += 1
    jointly = set.intersection(*(set().union(*v.values()) for v in visibility.values()))
    total = sum(counts.values())
    alias_safety=Counter()
    for node in graph['nodes']:
        by_session=defaultdict(list)
        for m in node['members']:
            by_session[owner_sources[m['id']]].append(m['id'])
        for same_source in by_session.values():
            for a,b in combinations(same_source,2):
                va,vb=vote_name(member_votes[a]),vote_name(member_votes[b])
                alias_safety['unscored' if None in (va,vb) else 'correct' if va==vb else 'wrong']+=1
    atrium = sorted(name for name in jointly if name.startswith('tile_atrium/'))
    return dict(nodes=len(graph['nodes']), shared_nodes_by_two_source_agreement={k:nodes[k] for k in ('correct','wrong','unscored')},
                wrong_shared_node_examples=wrong_nodes,wrong_shared_node_examples_truncated=len(wrong_nodes)<nodes['wrong'],
                confirmed_distinct_instances=len(set(correct_targets) & jointly),
                jointly_visible_instances=len(jointly),
                duplicate_shared_nodes=sum(len(ids)-1 for ids in correct_targets.values()),
                confirmed_furnishings=sorted(n for n in correct_targets if not n.startswith('architecture/')),
                source_alias_pairs={k:alias_safety[k] for k in ('correct','wrong','unscored')},
                same_view_node_collisions=dict(count=len(conflicting_captures),examples=collision_examples),
                atrium_distinct_supported_ids={n:sorted(correct_targets.get(n,())) for n in atrium},
                source_continuity_in_terminal_graph={r:continuity(s) for r,s in sorted(scores.items())},
                co_observed=dict(emitted_edges=total, supported_edges=counts['supported'],
                    contradicted_edges=counts['contradicted'], insufficient_evidence_edges=counts['unscored'],
                    precision_on_adjudicated=fraction(counts['supported'],counts['supported']+counts['contradicted']),
                    supported_fraction_of_all=fraction(counts['supported'],total),
                    distinct_true_pairs_recovered=len(set(recovered)&eligible),
                    eligible_truth_pairs=len(eligible), distinct_pair_recall=fraction(len(set(recovered)&eligible),len(eligible)),
                    duplicate_supported_edges=sum(n-1 for n in recovered.values())))


def effective_cutoff_groups(snapshot):
    """Two-rover graph: require BOTH canonical membership and its live edge.

    The estimator retains an accepted decision when a later union would merge
    two owners from one rover. Its explicit same-source conflict veto excludes
    that edge from the actual group AND from the camera roster.
    """
    groups = [g for g in snapshot['global_entities'] if len(g['members']) >= 2]
    active_edges = {frozenset(e['members']) for e in snapshot['entity_links']
                    if e.get('state')=='accepted' and e.get('reason')!='same_source_identity_conflict'
                    and all(e.get(k) is True for k in ('active','alignment_valid','compatible_current'))}
    if (any(len(g['members']) != 2 for g in groups)
            or {frozenset(m['id'] for m in g['members']) for g in groups} != active_edges):
        raise ValueError('Expect two-source, currently compatible effective memberships')
    return groups


def evaluate(path):
    from replay_part_links import load_inputs
    from score_recorded_shared_ids import terminal_snapshot
    from stream_part_collisions import owner_steps
    from collab_scene_graph import build_scene_graph
    from collab_floor_equivalence import floor_equivalences
    from collab_furnishing_aliases import furnishing_aliases
    from collab_replay_cutoff import NAME, LIMIT

    path = Path(path).resolve()
    frozen = json.loads((path/'probe-keyframe-truth.json').read_bytes())
    snapshot = terminal_snapshot(path, frozen)
    if not re.fullmatch('[0-9a-f]{64}', str(frozen.get('estimator_cutoff_sha256'))):
        raise ValueError('Need an immutable route end estimator cutoff')
    backend, frames, _ = load_inputs(path)
    order = [f['id'] for f in frames]
    sources = {f['id']:(f['robot_id'], f['session_id']) for f in frames}
    active = {s['robot_id']:s['session_id'] for s in backend.sessions.values() if s['id'] in backend.robots.values()}
    # Validate the actual group, not every still-retained accepted proposal.
    groups = effective_cutoff_groups(snapshot)
    graph = build_scene_graph(frames, active, groups)
    aliases = floor_equivalences(frames) + furnishing_aliases(frames)
    revised = build_scene_graph(frames, active, groups, local_equivalences=aliases)
    steps, why = owner_steps(path, order)
    cutoff_path = path/NAME
    if cutoff_path.is_symlink() or not cutoff_path.is_file() or cutoff_path.stat().st_size > LIMIT:
        raise ValueError('Missing immutable cutoff')
    data = cutoff_path.read_bytes()
    if hashlib.sha256(data).hexdigest() != frozen['estimator_cutoff_sha256']:
        raise ValueError('Cutoff changed during evaluation')
    scene_steps, scene_reason = validated_scene_history(json.loads(data), path.name, order)
    local_overrides, shared_overrides = prefix_repair(frames, steps)
    # No GT is available to either graph construction or online owner events.
    cohort = load_cohort(path, physical_surfaces=True, include_point_votes=True)
    samples = observation_votes(cohort,frames)
    local, online = online_score(order,samples,cohort['visibility'],sources,steps)
    prefix_local, prefix_shared = online_score(order,samples,cohort['visibility'],sources,steps,
        raw_overrides=local_overrides, shared_overrides=shared_overrides)
    published = online_score(order,samples,cohort['visibility'],sources,scene_steps)[1] if scene_steps is not None else None
    result = terminal_score(graph,order,samples,cohort['visibility'],sources)
    repaired = terminal_score(revised,order,samples,cohort['visibility'],sources)
    from score_atrium_revisit import run as score_revisit
    revisit=score_revisit(path,frozen,frames,cohort['visibility'],samples,local_overrides,shared_overrides,steps,scene_steps,node_names)
    judge_sources = [Path(__file__),SIM/'object_truth.py',Path(__file__).with_name('score_entities.py')]
    if revisit is not None:judge_sources.append(Path(__file__).with_name('score_atrium_revisit.py'))
    production_sources = [SIM.parents[1]/'crossmaps_dino_experimental'/('collab_'+name+'.py')
                          for name in ('scene_graph','floor_equivalence','furnishing_aliases')]
    digest = lambda files: hashlib.sha256(b'\0'.join(p.read_bytes() for p in files)).hexdigest()
    return dict(schema=1, kind='ground_truth_scene_graph_evaluation', run_id=path.name, retained_captures=len(order),
                cutoff_sha256=frozen.get('estimator_cutoff_sha256'),
                capture_order_sha256=hashlib.sha256('\n'.join(order).encode()).hexdigest(),
                judge_sha256=digest(judge_sources), read_model_sha256=digest(production_sources),
                policy=dict(support='sparse classified measured depth; named floors and walls included',
                    visibility_policy=POLICY, joint_relation='co-observed, not spatial contact',
                    node_naming='>=2 other named/structure captures, >=70% majority',
                    causal_scope='raw direct local owners and actual post-capture native decisions only',
                    terminal_scope='route-end membership; relations only on retained production witnesses'),
                local_at_capture=local, shared_at_capture=online, online_unavailable_reason=why,
                actual_scene_shared_at_capture=published, scene_history_unavailable_reason=scene_reason,
                prefix_replay=dict(local=prefix_local, shared=prefix_shared,
                    paired_transitions=paired_transition_audit(frames,samples,cohort['visibility'],local_overrides)),
                graph_budgets=graph['coverage'], terminal_scene_graph=result,
                repaired_graph_budgets=revised['coverage'], terminal_repaired_scene_graph=repaired,
                atrium_revisit=revisit,
                reversible_source_repairs=dict(applied=len(revised['local_equivalences']),
                    pending=len(revised['pending_equivalences'])))


def publish_sidecar(directory, result):
    path = Path(directory)
    if (path.is_symlink() or path.resolve().parent != (SIM/'.runtime').resolve()
            or not re.fullmatch(r'\d{8}-\d{6}-\d+',path.name) or result.get('run_id') != path.name
            or result.get('kind') != 'ground_truth_scene_graph_evaluation' or result.get('schema') != 1):
        raise ValueError('Only a validated simulator run may own an evaluation sidecar')
    dest = path/'scene-graph-evaluation.json'
    data = json.dumps(result,indent=2,allow_nan=False).encode()+b'\n'
    limit = 1024*1024
    if len(data) > limit or dest.is_symlink():
        raise ValueError('Invalid scene graph evaluation sidecar')
    exists = dest.exists()
    if exists:
        if not dest.is_file() or dest.stat().st_size > limit:
            raise ValueError('Refusing to replace an unknown file')
        previous = dest.read_bytes()
        if previous == data: return dest
        prior = json.loads(previous)
        if not isinstance(prior, dict) or any(prior.get(k) != result[k] for k in
                ('kind','schema','run_id','cutoff_sha256','capture_order_sha256')):
            raise ValueError('Refusing to replace a different experiment')
    with tempfile.NamedTemporaryFile(dir=path, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(data); f.flush()
            if exists: os.replace(temp,dest)
            else: os.link(temp,dest)
        finally: temp.unlink(missing_ok=True)
    return dest


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    dests = parser.add_mutually_exclusive_group()
    dests.add_argument('--output', type=Path, help='New report path outside runtime recordings')
    dests.add_argument('--write-sidecar', action='store_true',help='Atomically publish the evaluation sidecar to this frozen run')
    args = parser.parse_args()
    if args.output and ('.runtime' in args.output.resolve().parts or args.output.exists()):
        parser.error('Supply a new report path outside recordings')
    result = evaluate(args.run)
    report = json.dumps(result, indent=2, allow_nan=False)+'\n'
    if args.write_sidecar:
        print(publish_sidecar(args.run, result))
    elif args.output:
        with args.output.open('x', encoding='utf-8') as f:
            f.write(report)
    else:
        print(report, end='')

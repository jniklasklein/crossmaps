"""Paired route-end test of warped local membership in the production shared-ID matcher.

Both arms start new identity ledgers on exactly the same retained captures and
estimated terminal pose graph. Only owners of existing, measured surfaces may
change. A warp is a derived ownership hint, not an extra point, descriptor,
camera capture, explicit observation for late binding, or cross-rover vote.
This tests the decision backend offline; it is NOT live persistence, camera
mask IoU, or time to first shared ID.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from replay_part_groups import fresh_backend, graph
from replay_part_links import load_inputs
from score_recorded_shared_ids import load_cohort, score_cohort, terminal_snapshot
from collab_backend import identifier
from collab_shared_ids import effective_shared_roster


def warp_edits(frames, treatment):
    """Extract ONLY null -> previously measured local-owner edits; fail closed."""
    if len(frames) != len(treatment):
        raise ValueError('Warp changed the frozen capture cohort')
    edits, native_owners, last_stamp = {}, defaultdict(set), {}
    for f, g in zip(frames, treatment):
        if any(f[k] != g[k] for k in ('id', 'robot_id', 'session_id', 'stamp_ns')):
            raise ValueError('Warp changed capture order or source')
        source = (f['robot_id'], f['session_id'])
        if source in last_stamp and f['stamp_ns'] <= last_stamp[source]:
            raise ValueError('Non-advancing same-source capture timestamps')
        last_stamp[source] = f['stamp_ns']
        if len(f['surfaces']) != len(g['surfaces']):
            raise ValueError('Warp added or removed a measured surface')
        seen_sids = set()
        for old, new in zip(f['surfaces'], g['surfaces']):
            sid = str(old['local_id'])
            if old['local_id'] != new['local_id'] or sid in seen_sids:
                raise ValueError('Ambiguous or reordered source measurement')
            seen_sids.add(sid)
            for name in ('points_camera', 'clip', 'dino', 'capture_dino', 'quality'):
                left, right = old.get(name), new.get(name)
                if left is not right and (left is None or right is None or not np.array_equal(left, right, equal_nan=True)):
                    raise ValueError('Warp changed measured support or descriptors')
            a, b = old['entity_id'], new['entity_id']
            if a == b:
                continue
            if a is not None or b is None or str(b) not in native_owners[source]:
                raise ValueError('Warp attempted to replace an owner or use an unmeasured source owner')
            edits[(f['id'], sid)] = str(b)
        # Native captures only, never add derived IDs as new seeds.
        native_owners[source].update(str(s['entity_id']) for s in f['surfaces'] if s['entity_id'] is not None)
    return edits


def bind_measured(native, edits):
    """Existing independently determined late-bound owners take precedence."""
    merged = dict(native)
    counts = Counter()
    for key, eid in edits.items():
        if key in native:
            counts['already_assigned' if native[key] == eid else 'native_conflict_kept'] += 1
        else:
            merged[key] = eid
            counts['added'] += 1
    return merged, dict(counts)


def predict(seed, frames, memberships, run, name, edits):
    b = fresh_backend(seed)
    b._scene_floor_cache = b._scene_furnishing_cache = None
    b.keyframes = {f['id']: f for f in frames}
    # This is the single source-assignment boundary being ablated. Original
    # observations stay immutable: the RGB-D matcher sees the exact same
    # points and only real capture pairs can form independent witnesses.
    observed={}
    original_evidence=b._entity_evidence
    def observe():
        evidence=original_evidence()
        for (fid,sid),owner in edits.items():
            f=b.keyframes[fid]
            member=identifier('entity', f['robot_id'], f['session_id'], owner)
            e=evidence.get(member, {})
            observed[fid,sid]=dict(endpoint_in_evidence=bool(e),
                retained_witness_frame=fid in e.get('frames', ()),
                retained_witness_surface=sid in e.get('witness_surfaces', {}).get(fid, ()))
        return evidence
    with patch('collab_backend.delayed_memberships', return_value=memberships), patch.object(b,'_entity_evidence',observe):
        b._update_entities()
    result = graph(b, run, name)
    sessions = {r: b.sessions[s]['session_id'] for r, s in b.robots.items()}
    roster = effective_shared_roster(b.scene_inputs(), sessions)
    table={m['id']: g['id'] for g in roster for m in g['members']}
    for (fid,sid),d in observed.items():
        f=b.keyframes[fid]
        member=identifier('entity', f['robot_id'], f['session_id'], edits[fid,sid])
        d['shared_id']=table.get(member)
        d['n_current_proposals']=sum(l.get('state')=='proposed' and l.get('compatible_current') is True
                                     and member in l['members'] for l in b.entity_links.values())
    return result, table, observed


def judged(cohort, prediction, owners):
    # Refuse to count proposed, suspended, or previously incompatible decisions.
    snap = dict(prediction, entity_links=[link for link in prediction['entity_links']
                if link.get('state') == 'accepted' and all(link.get(k) is True for k in
                   ('active', 'compatible_current', 'alignment_valid'))])
    results = score_cohort(cohort, entity_ids=owners, identity_snapshot=snap)
    score = results['collaborative']
    kept = ('effective_links', 'correct_links', 'wrong_links', 'unscored_links', 'structure_only_links',
            'recovered_shared_visible_objects', 'shared_visible_objects', 'both_rovers_entity_support')
    info = {k: score[k] for k in kept}
    info['recovered_names'] = score['recovered_names']
    role = lambda n: 'architecture' if n.startswith('architecture/') else 'furnishings'
    info['by_role'] = {r: {'recovered': sum(role(n) == r for n in score['recovered_names']),
                            'jointly_visible': sum(role(n) == r for n in score['shared_visible_names'])}
                       for r in ('architecture','furnishings')}
    info['wrong_pairs'] = [row['truth'] for row in score['link_results'] if row['outcome'] == 'wrong']
    links = {row['link']: (row['outcome'],row['truth']) for row in score['link_results']}
    return info, links


def strict_cutoff(cohort, frames, changed, rosters, history):
    """Same repeated-owner and clean-group predicate as the published-ID funnel.

    The historical arm has a genuine per-capture ledger. Replay arms have a
    terminal roster only. Supply that roster at the last observation and expose
    ONLY cutoff statistics: there is no fabricated earlier decision history.
    """
    from score_owner_conversion import conversion
    from score_scene_graph import observation_votes, node_names
    order=[f['id'] for f in frames]
    robots={f['id']:f['robot_id'] for f in frames}
    def votes(c,fs):
        return {fid:node_names(v) for fid,v in observation_votes(c,fs).items()}
    direct=votes(cohort,frames)
    amended={(f['id'],str(s['local_id'])):s['entity_id'] for f in changed for s in f['surfaces']}
    # Keep the independent depth-checked surface point votes and per-capture
    # pooling; the sensitivity analysis changes only the proposed local owner.
    rows=[dict(r,raw_eid=amended[r['frame'],r['raw_sid']]) for r in cohort['rows']]
    with_derived=votes(dict(cohort,rows=rows),changed)
    def summarize(observations,steps):
        out=conversion(order,robots,cohort['visibility'],observations,steps)
        states=out['final_states']
        return dict(jointly_visible=out['jointly_visible'],states=states,
            repeatedly_owned_on_both=sum(states.get(k,0) for k in ('both_local','shared','conflicting_group')),
            clean_common_id=states.get('shared',0),
            shared_names=sorted(n for n,v in out['objects'].items() if v['final_state']=='shared'))
    def at_end(table):
        return [(fid,sorted(table.items()) if fid==order[-1] else []) for fid in order]
    return dict(scope='Cutoff only: repeated at >=2 capture votes with >=80% agreement incl. unknowns for each local owner on both rovers; same shared ID with no conflicting repeatedly named object.',
                recorded_published=summarize(direct,history),
                control_terminal_roster=summarize(direct,at_end(rosters[0])),
                warp_terminal_original_direct_votes=summarize(direct,at_end(rosters[1])),
                warp_terminal_including_derived_assignments=summarize(with_derived,at_end(rosters[1])))


def compare(run, *, max_gap_s=12., step=4):
    from warp_measured_owners import apply_frame_warp

    run = Path(run).resolve()
    frozen = json.loads((run/'probe-keyframe-truth.json').read_bytes())
    if not frozen.get('estimator_cutoff_sha256'):
        raise ValueError('Requires a matched frozen route-end estimator pose graph')
    recorded = terminal_snapshot(run, frozen)
    seed, frames, native = load_inputs(run)
    # Do not let a caller overwriting a row in place alter the baseline.
    warp_input = [dict(f, surfaces=[dict(s) for s in f['surfaces']]) for f in frames]
    changed, stats = apply_frame_warp(warp_input, max_gap_s=max_gap_s, step=step)
    edits = warp_edits(frames, changed)
    treatment, counts = bind_measured(native, edits)
    base, roster_a, traces_a = predict(seed, frames, native, run.name, 'native', edits)
    test, roster_b, traces_b = predict(seed, frames, treatment, run.name, 'warp_measured', edits)
    # Geometry/GT labels only enter scoring after both predictions exist.
    cohort = load_cohort(run, physical_surfaces=True, include_point_votes=True)
    grades={(r['frame'],r['raw_sid']):(r['kind'],r['truth']) for r in cohort['rows']}
    history, _ = judged(cohort, recorded, None)
    before, a = judged(cohort, base, native)
    after, b = judged(cohort, test, treatment)
    by_id = {f['id']:(f['robot_id'],f['stamp_ns']) for f in frames}
    result = dict(schema=1, run=run.name, captures=len(frames),
        frame_id_sha256=hashlib.sha256('\n'.join(f['id'] for f in frames).encode()).hexdigest(),
        estimator_cutoff_sha256=frozen['estimator_cutoff_sha256'],
        scope='Independent cold terminal identity solves on the identical frozen estimated poses and measurements; not historical or online timings.',
        scoring='Named surfaces from the independent Gazebo judge; sparse surface/endpoint majority, not camera IoU.',
        warp=stats, raw_warp_edits=len(edits), derived_binding_counts=counts,
        capture_edits=[dict(frame=f,robot=by_id[f][0],stamp_ns=by_id[f][1],local_segment=s,
                            warped_owner=w,native_delayed_owner=native.get((f,s)),
                            new_derived_binding=(f,s) not in native,
                            scored_surface_kind=grades[f,s][0],scored_surface_truth=grades[f,s][1],
                            control_evidence=traces_a[f,s],warp_evidence=traces_b[f,s])
                       for (f,s),w in sorted(edits.items())],
        recorded_historical_terminal=history, control=before, with_warp=after,
        native_effective_link_changes=dict(added=sorted(b.keys()-a.keys()), lost=sorted(a.keys()-b.keys()),
            changed_outcome=[{'id':k,'control':a[k],'with_warp':b[k]} for k in sorted(a.keys() & b.keys()) if a[k]!=b[k]]),
        shared_camera_roster=dict(control_unique_ids=len(set(roster_a.values())),
            warp_unique_ids=len(set(roster_b.values())), changed_source_members=sum(roster_a.get(k)!=roster_b.get(k)
                for k in roster_a.keys() | roster_b.keys()),
            scope='Effective eligible local-owner to canonical-ID mappings, not rendered pixel accuracy.'))
    from warp_local_metrics import local_score
    result['local_measured_ownership'] = dict(control=local_score(cohort, frames),
                                              with_warp=local_score(cohort, changed))
    from collab_replay_cutoff import NAME
    from score_scene_graph import validated_scene_history
    data=(run/NAME).read_bytes()
    if hashlib.sha256(data).hexdigest()!=frozen['estimator_cutoff_sha256']:
        raise ValueError('Estimator cutoff changed after replay')
    history,why=validated_scene_history(json.loads(data),run.name,[f['id'] for f in frames])
    if history is None:
        result['strict_repeated_owner_cutoff']={'status':'published_history_unavailable','reason':why}
    else:
        result['strict_repeated_owner_cutoff']=strict_cutoff(cohort,frames,changed,(roster_a,roster_b),history)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--max-gap-s', type=float, default=12.)
    parser.add_argument('--step', type=int, default=4)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    if args.output and (args.output.exists() or '.runtime' in args.output.resolve().parts):
        parser.error('Output must be a new file outside recording storage')
    result = json.dumps(compare(args.run, max_gap_s=args.max_gap_s, step=args.step), indent=2, allow_nan=False)
    if args.output:
        with args.output.open('x') as out:
            out.write(result+'\n')
    else:
        print(result)

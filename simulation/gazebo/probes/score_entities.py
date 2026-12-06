"""Evaluate saved CrossMaps instance evidence against independent Gazebo geometry.

Reads only capture-time, run-matched observations. Writes an evaluation sidecar
only when explicitly requested. No ROS, mapper replay, inferred oracle pose, or
predicted map pose. Scores sparse archived support; this is NOT dense mask IoU.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import numpy as np

SIM = Path(__file__).resolve().parents[1]
APP = SIM.parents[1] / 'crossmaps_dino_experimental'
sys.path.insert(0, str(SIM))
BACKGROUND = '<structure>'
POLICY = dict(stride=4, min_visible_fraction=.00075, prominent_fraction=.005, min_known_points=6,
              min_known_fraction=.5, min_majority=.7)


def ratio(n, d):
    return n / d if d else None


def uid(*parts):
    # Same immutable local ID as collab_backend.identifier, without importing
    # the inference / ROS stack into the independent evaluator.
    return hashlib.sha256(json.dumps(parts, separators=(',', ':')).encode()).hexdigest()[:20]


def classify(votes, total, policy=POLICY):
    """Votes contain only modeled targets and confirmed background; never void."""
    known = sum(votes.values())
    if known < policy['min_known_points'] or known < total * policy['min_known_fraction']:
        return None, 'unknown'
    label, count = votes.most_common(1)[0]
    if count < known * policy['min_majority']:
        return None, 'mixed'
    return label, 'structure' if label == BACKGROUND else 'object'


def surface_votes(points, depth, K, labels, instances, stride):
    """Reproject actual archived support. Do not claim adjacent boundary pixels.

    For non-grid pixels all neighboring oracle samples must agree in identity
    and depth. Never clamp off-image or occluded points into a nearby label.
    """
    p = np.asarray(points)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError('Invalid saved support shape')
    p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > 0)]
    if not len(p):
        return Counter()
    uv = p[:, :2] / p[:, 2:] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    good = ((uv >= -.49) & (uv < np.array(depth.shape[::-1])-.5)).all(axis=1)
    u, v = np.rint(uv[good]).astype(int).T
    z = p[good, 2]
    x0, x1, y0, y1 = u//stride, (u+stride-1)//stride, v//stride, (v+stride-1)//stride
    good = (x1 < labels.shape[1]) & (y1 < labels.shape[0])
    x0, x1, y0, y1, z, u, v = (a[good] for a in (x0, x1, y0, y1, z, u, v))
    picked = labels[y0, x0]
    good = (picked >= 0) & (np.abs(depth[v, u]-z) <= .005)
    for yy, xx in ((y0,x0), (y0,x1), (y1,x0), (y1,x1)):
        good &= (labels[yy, xx] == picked) & (np.abs(depth[yy*stride, xx*stride]-z) <= .025+.01*z)
    nums, counts = np.unique(picked[good], return_counts=True)
    return Counter({instances[int(k)] if k else BACKGROUND: int(c) for k, c in zip(nums, counts)})


def pairs(counter):
    return sum(n*(n-1)//2 for n in counter.values())


def association(rows, field, cross=False):
    """Pairwise association on strong target witnesses at *different* captures.

    Missing IDs act as independent singletons (and reduce recall). A same-view
    split cannot inflate the association metric. Repeated views are correlated,
    so return counts, not independent-sample confidence intervals.
    """
    counts = [Counter() for _ in range(3)]
    exclusions = [Counter() for _ in range(3)]
    groups = defaultdict(Counter)
    tracks_per_target = defaultdict(set)
    for i, r in enumerate(rows):
        track, truth = r[field], r['truth']
        if track is not None and truth is not None:
            groups[track][truth] += 1
        if truth in (None, BACKGROUND):
            continue
        if track is None:
            track = ('missing', i)
        else:
            tracks_per_target[truth].add(track)
        exclusion = r['robot'] if cross else r['frame']
        for j, key in enumerate((truth, track, (truth, track))):
            counts[j][key] += 1
            exclusions[j][(exclusion, key)] += 1
    true, predicted, matched = [pairs(c)-pairs(e) for c,e in zip(counts,exclusions)]
    anchored = {k:v for k,v in groups.items() if any(t != BACKGROUND for t in v)}
    return dict(distinct_ids=len({r[field] for r in rows if r[field] is not None}),
                ids_with_target_support=len(anchored),
                ids_spanning_multiple_objects=sum(sum(t != BACKGROUND for t in v)>1 for v in anchored.values()),
                fragmented_objects=sum(len(v)>1 for v in tracks_per_target.values()),
                ids_per_object={k:len(v) for k,v in sorted(tracks_per_target.items())},
                dominant_label_purity=ratio(sum(max(v.values()) for v in anchored.values()),
                                            sum(sum(v.values()) for v in anchored.values())),
                correct_pairs=matched, predicted_same_pairs=predicted, true_same_pairs=true,
                pair_precision=ratio(matched,predicted), pair_recall=ratio(matched,true))


def summarize_local(rows, visibility, frames, prominent=None):
    visible = {(f,t) for f, ts in visibility.items() for t in ts}
    obj = [r for r in rows if r['kind']=='object']
    got = {(r['frame'],r['truth']) for r in obj} & visible
    got_e = {(r['frame'],r['truth']) for r in obj if r['entity'] is not None} & visible
    substantial = {(f,t) for f,ts in (prominent or {}).items() for t in ts}
    counts = Counter(r['kind'] for r in rows)
    by_target = {t:dict(visible_views=sum(k[1]==t for k in visible),
                        segment_views=sum(k[1]==t for k in got),
                        entity_views=sum(k[1]==t for k in got_e)) for t in sorted({k[1] for k in visible})}
    return dict(frames=frames, visible_objects=len(by_target), detected_objects=sum(x['segment_views']>0 for x in by_target.values()),
                visible_object_views=len(visible), detected_object_views=len(got), entity_object_views=len(got_e),
                object_view_recall=ratio(len(got),len(visible)), entity_view_recall=ratio(len(got_e),len(visible)),
                prominent_visible_object_views=len(substantial), prominent_segment_views=len(got&substantial),
                prominent_entity_views=len(got_e&substantial),
                prominent_segment_recall=ratio(len(got&substantial),len(substantial)),
                prominent_entity_recall=ratio(len(got_e&substantial),len(substantial)),
                segment_observations=len(rows), labeled_object_observations=len(obj), background_observations=counts['structure'],
                mixed_observations=counts['mixed'], unknown_observations=counts['unknown'],
                identity_assigned_on_target=ratio(sum(r['entity'] is not None for r in obj),len(obj)),
                segment_identity=association(rows,'segment'), entity_identity=association(rows,'entity'), objects=by_target)


def missed_id_audit(rows, prominent):
    """Offline-only retrospective attribution; counts retained *captures*, not frames of continuous tracking."""
    ids_at_some_time=set()
    support=defaultdict(lambda:defaultdict(set))
    with_id_on=set()
    missing=set()
    by_view=defaultdict(list)
    for r in rows:
        s,t,f=r['segment'],r['truth'],r['frame']
        if r['entity'] is not None:
            ids_at_some_time.add(s)
        if t is None:
            continue
        support[s][t].add(f)
        if t==BACKGROUND:
            continue
        (missing if r['entity'] is None else with_id_on).add((s,t))
        by_view[f,t].append(r)
    def persist(s,t):
        n=len(support[s][t])
        return 'one' if n==1 else 'two' if n==2 else 'three_plus'
    def coherent(s,t):
        # No classified observation of another physical object, and at least
        # 70% target versus structural support over known capture labels.
        v=support[s]
        return (set(v) <= {t,BACKGROUND} and
                len(v[t]) >= POLICY['min_majority']*sum(map(len,v.values())))
    never=sorted((s,t) for s,t in missing if s not in ids_at_some_time)
    hist=Counter(persist(s,t) for s,t in never)
    levels=('entity_this_capture','segment_has_id_on_target_elsewhere','coherent_never_id_3plus',
            'segment_has_id_only_unresolved_or_elsewhere','mixed_never_id_3plus','never_id_two','never_id_one')
    prominent_counts=Counter()
    for f,targets in prominent.items():
        for t in targets:
            obs=by_view.get((f,t),[])
            if not obs:
                prominent_counts['no_classified_segment']+=1
                continue
            def level(r):
                s=r['segment']
                if r['entity'] is not None: return levels[0]
                if (s,t) in with_id_on: return levels[1]
                k=persist(s,t)
                if k=='three_plus' and s not in ids_at_some_time and coherent(s,t): return levels[2]
                if s in ids_at_some_time: return levels[3]
                return levels[4] if k=='three_plus' else levels[5] if k=='two' else levels[6]
            # One object/view can have multiple parts: attribute once to the
            # strongest identity opportunity, in the declared priority order.
            prominent_counts[min(map(level,obs),key=levels.index)]+=1
    return dict(target_segment_tracks_missing_id_at_least_once=len(missing),never_id_segment_target_tracks=len(never),
                never_id_distinct_segment_ids=len({s for s,_ in never}),
                never_id_same_target_capture_counts={k:hist[k] for k in ('one','two','three_plus')},
                coherent_never_id_three_plus_tracks=sum(persist(s,t)=='three_plus' and coherent(s,t) for s,t in never),
                segment_targets_with_id_on_target_elsewhere=len(missing&with_id_on),
                segment_targets_with_id_but_never_on_that_target=sum(s in ids_at_some_time and (s,t) not in with_id_on for s,t in missing),
                prominent_object_views=sum(prominent_counts.values()),
                prominent_breakdown={k:prominent_counts[k] for k in ('no_classified_segment',*levels)})


def member_groups(links, snapshot_groups, rows):
    """Use actual displayed membership when available, otherwise checkpoint gates."""
    sources = {r['entity']:r['robot'] for r in rows if r['entity'] is not None}
    if snapshot_groups is not None:
        out = {}
        for group in snapshot_groups:
            for member in group['members']:
                key = member['id']
                if key in out:
                    raise ValueError('Duplicate global group member')
                out[key] = group['id']
        return out
    # Production forbids two identities from the same source in a group.
    # This fallback is for historical recordings without the terminal groups.
    assigned = {}
    for link in links:
        a,b = link['members']
        if (not all(link.get(k) for k in ('active','alignment_valid','compatible_current')) or
                a not in sources or b not in sources or sources[a]==sources[b] or a in assigned or b in assigned):
            continue
        assigned[a] = assigned[b] = link['id']
    return assigned


def collaborative(rows, visibility, links, groups):
    # Unaligned/orphan local identities remain separate; no forced matches.
    joined = [dict(r, group=groups.get(r['entity'],r['entity'])) for r in rows]
    objects_per_rover = [set(t for targets in robot.values() for t in targets) for robot in visibility.values()]
    shared = set.intersection(*objects_per_rover) if len(objects_per_rover) >= 2 else set()
    votes = defaultdict(Counter)
    captures = defaultdict(set)
    with_segment = {robot:set() for robot in visibility}
    with_entity = {robot:set() for robot in visibility}
    for r in rows:
        if r['truth'] in visibility[r['robot']].get(r['frame'],set()):
            with_segment[r['robot']].add(r['truth'])
            if r['entity'] is not None:
                with_entity[r['robot']].add(r['truth'])
        if r['entity'] is not None and r['truth'] is not None:
            votes[r['entity']][r['truth']] += 1
            captures[r['entity']].add(r['frame'])
    def majority(member):
        v = votes[member]
        if not v:
            return None
        label, n = v.most_common(1)[0]
        return label if n/sum(v.values()) >= POLICY['min_majority'] else None
    classes, proposals = Counter(), Counter()
    recovered, details = set(), []
    for link in links:
        a,b = link['members']
        grouped = groups.get(a) is not None and groups.get(a)==groups.get(b)
        current_proposal = (link.get('state') == 'proposed' and link.get('alignment_valid')
                            and link.get('compatible_current'))
        if not (grouped or current_proposal):
            continue
        l,r = majority(a),majority(b)
        if None in (l,r):
            outcome='unscored'
        elif l==r==BACKGROUND:
            outcome='structure_only'
        elif l==r:
            outcome='correct'
        else:
            outcome='wrong'
        if not grouped:
            proposals[outcome]+=1
            continue
        if outcome=='correct':
            recovered.add(l)
        classes[outcome]+=1
        details.append(dict(link=link['id'], outcome=outcome, truth=[l,r],
                            classified_surface_observations=[sum(votes[a].values()),sum(votes[b].values())],
                            classified_captures=[len(captures[a]),len(captures[b])]))
    joint_segments = set.intersection(*with_segment.values()) & shared
    joint_entities = set.intersection(*with_entity.values()) & shared
    return dict(shared_visible_objects=len(shared), recovered_shared_visible_objects=len(recovered & shared),
                current_proposals={k:proposals[k] for k in ('correct','wrong','structure_only','unscored')},
                shared_object_recall=ratio(len(recovered & shared),len(shared)),
                both_rovers_segment_support=len(joint_segments), both_rovers_entity_support=len(joint_entities),
                recovery_given_local_entities=ratio(len(recovered & joint_entities),len(joint_entities)),
                effective_links=sum(classes.values()), correct_links=classes['correct'], wrong_links=classes['wrong'],
                structure_only_links=classes['structure_only'], unscored_links=classes['unscored'],
                target_link_precision=ratio(classes['correct'],classes['correct']+classes['wrong']),
                shared_visible_names=sorted(shared), recovered_names=sorted(recovered & shared),
                link_results=details, cross_rover_association=association(joined,'group',cross=True))


def load_cohort(sim_dir, *, physical_surfaces=False, include_point_votes=False, predicted_surfaces=None):
    """Judge either the recorded samples or a complete estimator-produced surface bank.

    A changed mask requires new votes from its measured points; reusing votes
    under an unchanged segment ID would silently score the old segmentation.
    Poses, image calibration and visibility always come from the original run.
    """
    from object_truth import ObjectTruth
    sim_dir = Path(sim_dir).resolve()
    run_id = sim_dir.name
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',run_id):
        raise ValueError('Pass one timestamped simulation run directory')
    folder = APP/'.runtime'/'collaboration'/('benchmark-'+run_id)/'evidence'
    read = lambda path: json.loads(path.read_text(encoding='utf-8'))
    truth = read(sim_dir/'probe-keyframe-truth.json')
    if truth.get('schema')!=1 or truth.get('run_id')!=run_id or truth['associated']!=len(truth['frames']):
        raise ValueError('Mismatched or malformed optical truth snapshot')
    if not 0 < len(truth['frames']) <= 2048:
        raise ValueError('No bounded capture-time truth sample')
    if predicted_surfaces is not None and set(predicted_surfaces)!=set(truth['frames']):
        raise ValueError('Predicted surfaces must cover precisely the frozen capture IDs')
    report = read(folder/'evaluation.json')
    if report['run_id']!=run_id or (report.get('benchmark') or {}).get('run_id')!=run_id:
        raise ValueError('Recording and ground truth run IDs differ')
    scene = ObjectTruth.from_sdf(sim_dir/'world'/'crossmaps_lab.sdf',physical_surfaces=physical_surfaces)
    state = read(folder/'state.json')
    if state.get('schema')!='crossmaps_collaborative_store_v1' or set(state['robots'])!={'rover_a','rover_b'}:
        raise ValueError('Missing original two-rover checkpoint')
    frame_index = {(key, robot):source for robot,source in state['robots'].items()
                   for key in state['sessions'][source]['keyframe_ids']}
    visibility = {r:{} for r in state['robots']}
    prominent = {r:{} for r in state['robots']}
    rows = []
    point_votes = {} if include_point_votes else None
    stride=POLICY['stride']
    for key, rec in truth['frames'].items():
        robot = rec['robot']
        if not re.fullmatch('[0-9a-f]{20}',key) or (key,robot) not in frame_index:
            raise ValueError('Capture not present in original source session')
        with np.load(folder/f'frame-{key}.npz', allow_pickle=False) as f:
            meta = json.loads(str(f['metadata'].item()))
            if ((meta['id'],meta['robot_id'],meta['stamp_ns'],meta['source_id']) !=
                    (key,robot,rec['stamp_ns'],frame_index[key,robot])):
                raise ValueError('Capture identity/time mismatch')
            K,depth=f['K'],f['depth']
            labels=scene.label(depth,K,np.asarray(rec['T_world_camera']),stride=stride)
            ids,n=np.unique(labels[labels>0],return_counts=True)
            visibility[robot][key]={scene.instances[int(i)] for i,c in zip(ids,n) if c>=POLICY['min_visible_fraction']*labels.size}
            prominent[robot][key]={scene.instances[int(i)] for i,c in zip(ids,n) if c>=POLICY['prominent_fraction']*labels.size}
            if predicted_surfaces is None:
                surfaces=((s,f[f's{j}_points_camera']) for j,s in enumerate(meta['surfaces']))
            else:
                frame_surfaces=predicted_surfaces[key]
                if len(frame_surfaces)>256 or len({str(s['local_id']) for s in frame_surfaces})!=len(frame_surfaces):
                    raise ValueError('Invalid or duplicate predicted surfaces within one capture')
                surfaces=((s,s['points_camera']) for s in frame_surfaces)
            for surface,p in surfaces:
                votes=surface_votes(p,depth,K,labels,scene.instances,stride)
                if point_votes is not None:
                    point_votes[key,str(surface['local_id'])]=(votes,len(p))
                label,kind=classify(votes,len(p))
                seg=uid('segment',robot,meta['session_id'],surface['local_id'])
                rows.append(dict(robot=robot,frame=key,segment=seg,raw_sid=str(surface['local_id']),
                                 session=meta['session_id'], raw_eid=surface['entity_id'], truth=label,kind=kind))
    return dict(run_id=run_id, terminal_snapshot=truth.get('identity_snapshot'), rows=rows,
                **({'point_votes':point_votes} if point_votes is not None else {}),
                visibility=visibility, prominent=prominent, checkpoint_links=list(state['entity_links'].values()),
                frames=len(truth['frames']), retained=truth['retained'], checkpoint_frames=len(frame_index),
                modeled_objects=len(scene.instances))


def score_cohort(cohort, *, entity_ids=None, identity_snapshot=None, audit_missing_ids=False):
    """Apply estimator output to a fixed scoring cohort, without relabeling oracle support."""
    run_id=cohort['run_id']
    visibility, prominent=cohort['visibility'],cohort['prominent']
    snapshot = identity_snapshot if identity_snapshot is not None else cohort['terminal_snapshot']
    id_source = 'counterfactual_overrides' if entity_ids is not None else 'capture_time_ids'
    if entity_ids is None and snapshot is not None and snapshot.get('inferred_memberships'):
        entity_ids = {(key,str(sid)):str(eid) for key,sid,eid in snapshot['inferred_memberships'] if eid is not None}
        id_source = 'selected_snapshot_inferred_memberships'
    rows=[]
    for r in cohort['rows']:
        raw=(entity_ids or {}).get((r['frame'],r['raw_sid']),r['raw_eid'])
        rows.append(dict(r,entity=None if raw is None else uid('entity',r['robot'],r['session'],str(raw))))
    if id_source == 'counterfactual_overrides' and identity_snapshot is None:
        # Never attribute different local assignments to historic link decisions.
        snapshot = dict(schema=1,run_id=run_id,sample='counterfactual_local_only_no_shared_graph',
                        global_entities=[],entity_links=[])
    if snapshot is not None:
        if snapshot.get('schema')!=1 or snapshot.get('run_id')!=run_id:
            raise ValueError('Invalid membership snapshot identity')
        links, raw_groups = snapshot['entity_links'], snapshot['global_entities']
        source = snapshot['sample']
    else:
        links, raw_groups = cohort['checkpoint_links'],None
        source = 'latest checkpoint links reconstructed; not terminal membership'
    groups=member_groups(links,raw_groups,rows)
    local={r:summarize_local([row for row in rows if row['robot']==r],v,len(v),prominent[r]) for r,v in visibility.items()}
    if audit_missing_ids:
        for robot,result in local.items():
            result['missed_id_audit']=missed_id_audit([r for r in rows if r['robot']==robot],prominent[robot])
    evaluator_sha256 = hashlib.sha256(Path(__file__).read_bytes() + b'\0' + (SIM/'object_truth.py').read_bytes()).hexdigest()
    return dict(schema=1,run_id=run_id,status='ready',scope='sparse_retained_support',policy=POLICY,
                evaluator_sha256=evaluator_sha256,
                frames=cohort['frames'],retained_at_truth_snapshot=cohort['retained'],checkpoint_frames=cohort['checkpoint_frames'],
                identity_source=source, local_identity_source=id_source, local_id_overrides=len(entity_ids or {}),
                modeled_objects=cohort['modeled_objects'], local=local,
                collaborative=collaborative(rows,visibility,links,groups))


def evaluate(sim_dir, *, entity_ids=None, identity_snapshot=None, audit_missing_ids=False):
    """Optional predicted (frame, segment) assignments require their own derived cross-rover graph."""
    return score_cohort(load_cohort(sim_dir),entity_ids=entity_ids,identity_snapshot=identity_snapshot,
                        audit_missing_ids=audit_missing_ids)


def shadow_part_summary(result):
    if result is None:
        return None
    summary = {}
    for name in ('baseline','guarded'):
        arm = result['arms'][name]
        s, local = arm['shared'], arm['pooled_local']
        summary[name] = dict(correct_links=s['correct_links'], wrong_links=s['wrong_links'],
                             correct_pairs=local['correct_pairs'], predicted_same_pairs=local['predicted_same_pairs'],
                             true_same_pairs=local['true_same_pairs'])
    return summary


def shadow_link_summary(sim_dir, cohort):
    """Evaluate siloed part-link hypotheses; labels are not passed to the matcher."""
    from replay_part_links import load_inputs, compare_arms, score_arm, audit_points
    if Path(sim_dir).name != cohort['run_id']:
        raise ValueError('Cross-rover part evaluation belongs to a different run')
    backend,frames,ids=load_inputs(sim_dir)
    graphs=compare_arms(backend,frames,ids,cohort['run_id'])
    arm_ids={name:ids for name in graphs}
    # Extra challenger only with evidence actually recorded at capture. Do not
    # run the feature model a second time or invent appearance for legacy runs.
    from replay_layered_parts import prepare_appearance, layer
    fresh,_=prepare_appearance(frames)
    if fresh is not None:
        graphs['layered'],arm_ids['layered']=layer(backend,frames,fresh,ids,cohort['run_id'],baseline=graphs['baseline'])
    votes=audit_points(sim_dir,frames,graphs)
    metrics={}
    for name,result in graphs.items():
        score=score_arm(cohort,arm_ids[name],result,votes)
        a=score['accepted']
        metrics[name]={k:a[k] for k in ('recovered_shared_visible_objects','shared_visible_objects',
                                         'wrong_links','structure_only_links','unscored_links')}
        metrics[name]['spill_links']=sum(any(x['neighbor_spill'] for x in link['witness']['endpoints'])
                                        for link in score['links'] if link['effective'])
    from replay_patch_edges import compact_patch_reviews
    historical=cohort.get('terminal_snapshot')
    ref=historical or graphs['baseline']['snapshot']
    review=compact_patch_reviews(frames,graphs['anchor']['snapshot']['entity_links'],ref['global_entities'],limit=12)
    review['parent_basis']='route_end' if historical else 'pooled_replay'
    return metrics,review


def furnishing_miss_stages(objects):
    """Describe recorded support for misses; repeated ownership is not proof of a matching view."""
    out=dict(no_bilateral_segment=0,no_bilateral_owner=0,no_repeated_owner=0,repeated_unlinked=0)
    for obj in objects.values():
        if obj['role']!='furnishing' or obj['correct_shared_id']:continue
        a,b=(obj['source_support'][r] for r in ('rover_a','rover_b'))
        for field,key,minimum in (('classified_segment_captures','no_bilateral_segment',1),
                                  ('locally_owned_captures','no_bilateral_owner',1),
                                  ('best_single_id_captures','no_repeated_owner',2)):
            if min(a[field],b[field])<minimum:
                out[key]+=1
                break
        else:out['repeated_unlinked']+=1
    return out


def measured_part_summary(sim_dir,source,report):
    """Only a genuinely causal collision arm on the actual native cutoff; never use hindsight as a fallback."""
    frozen=json.loads((sim_dir/'probe-keyframe-truth.json').read_bytes())
    digest=frozen.get('estimator_cutoff_sha256')
    if (not isinstance(digest,str) or len(digest)!=64 or source.get('estimator_cutoff_sha256')!=digest
            or source.get('frame_ids_sha256')!=hashlib.sha256('\n'.join(sorted(frozen['frames'])).encode()).hexdigest()
            or source['run']!=report['run_id'] or source['captures']!=report['frames'] or source['native_control']!='actual'):
        raise ValueError('Measured-part replay does not match this exact native cutoff')
    r=source['results']['causal_native_active']
    if r.get('available') is not True:return None
    actual=report['physical_terminal']['by_role']['furnishing']
    if source['native_distinct']!=actual['correct']:raise ValueError('Different native shared-ID inventory')
    return dict(scope='causal_parts_not_canonical',native=actual['correct'],visible=actual['jointly_visible'],
                additional=len(r['distinct_new']),clean_additional=len(r['clean_new']),union=r['union'],
                proposals=r['retained'],redundant=r['excess_furnishing_ids_vs_union'],
                spill=r['neighbor_spill_links'],unscored=r['outcomes'].get('unscored',0))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sim_dir',type=Path); p.add_argument('--output',type=Path)
    p.add_argument('--audit-missing-ids',action='store_true',help='Break down misses by observation persistence')
    p.add_argument('--physical-terminal',action='store_true',help='Count real route-end shared IDs by furnishing, physical wall and floor (no graph rebuild)')
    parts=p.add_mutually_exclusive_group()
    parts.add_argument('--measured-part-replay',action='store_true',help='Run an additional source-pixel part replay, scored against contemporaneously active native IDs')
    parts.add_argument('--measured-part-report',type=Path,help='Reuse a previously scored, digest-bound native-occupancy replay of exactly this terminal cohort')
    p.add_argument('--part-shadow',action='store_true',help='Also score the experimental grouping on an isolated graph if capture-time mask metadata exists')
    p.add_argument('--part-link-shadow',action='store_true',help='Compare cross-rover matching of separate parts on isolated graphs at estimated poses')
    args=p.parse_args()
    cohort=load_cohort(args.sim_dir)
    report=score_cohort(cohort,audit_missing_ids=args.audit_missing_ids)
    if (args.physical_terminal or args.measured_part_replay or args.measured_part_report) and report['identity_source']=='terminal':
        from score_recorded_shared_ids import actual_terminal
        try:
            actual=actual_terminal(args.sim_dir)
            if actual['run']!=report['run_id'] or actual['captures']!=report['frames']:
                raise ValueError('physical score does not cover the same terminal run')
            report['physical_terminal']={key:actual[key] for key in (
                'kind','run','captures','by_role','effective_links','excess_confirmed_ids',
                'wrong_links','mixed_endpoint_links','unscored_links')}
            report['physical_terminal']['furnishing_misses']=furnishing_miss_stages(actual['objects'])
            from camera_id_agreement import score_frozen_camera_ids
            raster_score=score_frozen_camera_ids(args.sim_dir,json.loads((args.sim_dir/'probe-keyframe-truth.json').read_bytes()),
                                                 actual['objects'])
            if raster_score.get('status')=='scored' and raster_score['captures']==report['frames']:
                report['physical_terminal']['camera_masks']={k:raster_score[k] for k in (
                    'captures','jointly_visible','recovered','wrong_bilateral','ambiguous_or_insufficient')}
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            print(f'Optional physical instance score unavailable: {exc}',file=sys.stderr)
    if (args.measured_part_replay or args.measured_part_report) and 'physical_terminal' in report:
        try:
            if args.measured_part_report:
                path=args.measured_part_report
                if path.is_symlink() or not path.is_file() or path.stat().st_size>4*1024**2:raise ValueError('Invalid part-report file')
                source=json.loads(path.read_bytes())
            else:
                from stream_part_collisions import run
                source=run(args.sim_dir,None,None)
            summary=measured_part_summary(args.sim_dir,source,report)
            if summary is not None:report['measured_part_shadow']=summary
        except (OSError,ValueError,KeyError,TypeError,RuntimeError) as exc:
            print(f'Optional causal part comparison unavailable: {exc}',file=sys.stderr)
    if args.part_shadow:
        from replay_part_groups import compare
        try:
            summary=shadow_part_summary(compare(args.sim_dir, ('baseline','guarded'), scoring_cohort=cohort, require_recorded_masks=True))
            if summary is not None:
                report['part_shadow']=summary
        except (ValueError, KeyError, OSError) as exc:
            print(f'Optional shadow part comparison unavailable: {exc}',file=sys.stderr)
    if args.part_link_shadow:
        try:
            report['part_link_shadow'],report['part_reviews']=shadow_link_summary(args.sim_dir,cohort)
        except (ValueError, KeyError, OSError, RuntimeError) as exc:
            print(f'Optional cross-rover part comparison unavailable: {exc}',file=sys.stderr)
    payload=json.dumps(report,indent=2,allow_nan=False)+'\n'
    if args.output is None:
        print(payload,end='')
        return
    with tempfile.NamedTemporaryFile('w', dir=args.output.parent, delete=False) as tmp:
        name=Path(tmp.name)
        try:
            tmp.write(payload); tmp.flush()
            os.replace(name,args.output)
        finally:
            name.unlink(missing_ok=True)


if __name__=='__main__':
    main()

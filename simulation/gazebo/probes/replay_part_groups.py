"""Paired, read-only comparison of local part grouping and its downstream shared links.

Uses precisely the capture IDs in the frozen evaluation. All arms receive the
same checkpoint-optimized map poses, source-local observations and cross-rover
matcher. Rebuilds shared decisions from EMPTY in-memory link registries, not
by inheriting yesterday's acceptances. This is current evidence eligibility at
a common pose solution; not a chronological replay or an end-to-end live score.
"""
import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
from pathlib import Path
import re
import sys
from unittest.mock import patch

from score_entities import APP, BACKGROUND, POLICY, load_cohort, score_cohort, uid
sys.path.insert(0,str(APP))
from collab_backend import Backend
from collab_membership import delayed_memberships

ARMS = ('baseline','dino','geometry','guarded')


def apply_ids(frames, overrides):
    # New metadata dictionaries for this arm. The immutable capture arrays are
    # shared read-only; we do not overwrite any camera archive, including IDs.
    return {f['id']:dict(f,surfaces=[
        dict(s,entity_id=overrides.get((f['id'],str(s['local_id'])),s['entity_id']))
        for s in f['surfaces']]) for f in frames}


def fresh_backend(backend):
    b=copy.copy(backend)
    b.store_dir=None
    b.entity_links={}; b.entity_registry={}; b.entity_aliases={}
    b._entity_cache=[]; b.entity_exclusions=set()
    return b


def match_step(b, frames, overrides):
    b.keyframes=apply_ids(frames,overrides)
    # All arms, including baseline, were already late-bound against the same
    # untouched capture IDs. Never use the arm's new group IDs as "explicit"
    # witnesses to backfill a second generation of unobserved associations.
    with patch('collab_backend.delayed_memberships', return_value={}):
        b._update_entities()


def graph(b,run,arm):
    return dict(schema=1,run_id=run,sample='fixed_capture_parts_'+arm,
                global_entities=[dict(id=g['id'],members=g['members']) for g in b._entity_cache],
                entity_links=list(b.entity_links.values()))


def public_score(report):
    local={}
    for robot,r in report['local'].items():
        identity=r['entity_identity']
        local[robot]=dict(visible_object_views=r['visible_object_views'], entity_object_views=r['entity_object_views'],
                          **{k:identity[k] for k in ('correct_pairs','predicted_same_pairs','true_same_pairs',
                              'pair_precision','pair_recall','fragmented_objects','ids_spanning_multiple_objects')})
    pooled={k:sum(robot[k] for robot in local.values()) for k in (
        'correct_pairs','predicted_same_pairs','true_same_pairs','fragmented_objects',
        'ids_spanning_multiple_objects','entity_object_views','visible_object_views')}
    pooled['pair_precision']=(pooled['correct_pairs']/pooled['predicted_same_pairs']
                              if pooled['predicted_same_pairs'] else None)
    pooled['pair_recall']=(pooled['correct_pairs']/pooled['true_same_pairs']
                           if pooled['true_same_pairs'] else None)
    shared=report['collaborative']
    return dict(local=local, pooled_local=pooled, shared={k:shared[k] for k in ('correct_links','wrong_links','unscored_links',
                'structure_only_links','effective_links','shared_visible_objects','both_rovers_entity_support',
                'recovered_shared_visible_objects','recovered_names')})


def group_audit(rows, base, extra):
    """Judge each actual source-local group decision, not just aggregate ID metrics.

    Compare the assignment's transferred observations with original observations
    of the receiving identity, excluding the transfers. Each capture contributes
    at most one vote per label, so a surface split cannot dominate the majority.
    """
    endpoints=defaultdict(lambda:defaultdict(set))
    moved=defaultdict(lambda:defaultdict(set))
    all_transfers=set()
    for r in rows:
        k=(r['frame'],r['raw_sid']); original=base.get(k,r['raw_eid'])
        new=extra.get(k,original)
        local=(r['robot'],r['session'])
        truth=r['truth']
        if new!=original:
            src=('entity',str(original)) if original is not None else ('segment',r['raw_sid'])
            key=(*local,src,str(new)); all_transfers.add(key)
            if truth is not None: moved[key][truth].add(r['frame'])
        elif original is not None and truth is not None:
            endpoints[(*local,str(original))][truth].add(r['frame'])
    def majority(v):
        ranked=sorted(((len(stamps),label) for label,stamps in v.items()),reverse=True)
        return ranked[0][1] if ranked and ranked[0][0]>=.7*sum(n for n,_ in ranked) else None
    counts=Counter(); details=[]
    for robot,session,src,target in sorted(all_transfers):
        left=moved[robot,session,src,target]; right=endpoints[robot,session,target]
        l,r=majority(left),majority(right)
        category=('unscored' if None in (l,r) else 'structure_only' if l==r==BACKGROUND
                  else 'same_object' if l==r else 'different')
        counts[category]+=1
        details.append(dict(robot=robot,source=list(src),target_entity=target,outcome=category,
                            truth=[l,r],labeled_captures=[len(set().union(*v.values())) for v in (left,right)]))
    return dict(counts={c:counts[c] for c in ('same_object','different','structure_only','unscored')},pairs=details)


def pending_audit(rows, overrides, edges):
    """Score *currently supported*, pending candidate endpoints, not recovered objects.

    As for the published shared-object score, require a 70% majority of known
    surface labels per endpoint. This is accumulated identity evidence, not a
    claim about which pixels matched in an individual displayed image pair.
    """
    votes=defaultdict(Counter)
    for row in rows:
        raw=overrides.get((row['frame'],row['raw_sid']),row['raw_eid'])
        if raw is not None and row['truth'] is not None:
            key=uid('entity',row['robot'],row['session'],str(raw))
            votes[key][row['truth']]+=1
    def majority(key):
        if not votes[key]: return None
        label,n=votes[key].most_common(1)[0]
        return label if n>=POLICY['min_majority']*sum(votes[key].values()) else None
    counts=Counter()
    for link in edges:
        if link['state']!='proposed' or not link.get('compatible_current') or not link.get('alignment_valid'):
            continue
        a,b=(majority(k) for k in link['members'])
        cls=('unscored' if a is None or b is None else 'structure_only' if a==b==BACKGROUND
             else 'same_object' if a==b else 'different')
        counts[cls]+=1
    return {c:counts[c] for c in ('same_object','different','structure_only','unscored')}


def compare(sim_dir, modes=ARMS, prefix=False, mask_witnesses=False, *, scoring_cohort=None, require_recorded_masks=False):
    sim_dir=Path(sim_dir).resolve()
    run=sim_dir.name
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',run):
        raise ValueError('Expected an explicit timestamped simulation directory')
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+run)/'evidence'
    if not (folder/'state.json').is_file(): raise ValueError('Missing original two-rover checkpoint')
    # Select captures solely by their IDs. Do not pass any oracle pose or label
    # to the estimator; the geometry for matching is the ordinary restored map.
    frozen=json.loads((sim_dir/'probe-keyframe-truth.json').read_bytes())
    if frozen['run_id']!=run or len(frozen['frames'])!=frozen['retained'] or frozen['associated']!=frozen['retained']:
        raise ValueError('Need complete capture cohort with run-scoped truth for this experiment')
    if not modes or any(m not in ARMS for m in modes) or len(set(modes))!=len(modes):
        raise ValueError('Invalid ablation arms')
    backend=Backend.replay(folder)
    if backend.entity_exclusions or backend.config['shadow_mode']:
        raise ValueError('Refusing managed decisions or shadow-mode recordings')
    frames=sorted((backend.keyframes[k] for k in frozen['frames']),
                  key=lambda f:(f.get('received_monotonic',0),f['stamp_ns'],f['robot_id'],f['seq'],f['id']))
    if require_recorded_masks and not all('part_mask_pairs' in f for f in frames):
        return None  # No reconstructed or retroactively invented mask votes.
    if mask_witnesses:
        from replay_part_masks import attach_part_masks
        frames=attach_part_masks(frames,sim_dir)
    estimators={arm:fresh_backend(backend) for arm in modes}
    graphs={}; assignments={}
    for n in (range(1,len(frames)+1) if prefix else [len(frames)]):
        seen=frames[:n]
        base=delayed_memberships(seen)
        for arm in modes:
            if arm=='baseline':
                extra={}
            else:
                from collab_part_groups import part_group_report
                extra,_=part_group_report(seen,base,mode=arm)
            ids={**base,**extra}
            match_step(estimators[arm],seen,ids)
            if n==len(frames):
                graphs[arm]=graph(estimators[arm],run,arm)
                assignments[arm]=(ids,extra)
    # Only now do we read oracle poses + labeled simulator object geometry.
    cohort=load_cohort(sim_dir) if scoring_cohort is None else scoring_cohort
    if cohort['run_id']!=run:
        raise ValueError('Scoring cohort belongs to a different simulation')
    arms={}
    for arm,(ids,extra) in assignments.items():
        report=score_cohort(cohort, entity_ids=ids, identity_snapshot=graphs[arm])
        details=public_score(report)
        details.update(proposed_links=sum(l['state']=='proposed' for l in graphs[arm]['entity_links']),
                       currently_supported_pending=pending_audit(cohort['rows'],ids,graphs[arm]['entity_links']),
                       total_links=len(graphs[arm]['entity_links']),
                       scored_local_groups=group_audit(cohort['rows'],base,extra),
                       transferred_surface_observations=len(extra))
        arms[arm]=details
    if 'baseline' in arms:
        ref=set(arms['baseline']['shared']['recovered_names'])
        for arm in arms.values():
            now=set(arm['shared']['recovered_names'])
            arm['shared'].update(objects_gained_vs_baseline=sorted(now-ref),
                                 objects_lost_vs_baseline=sorted(ref-now))
    sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
    return dict(schema=1,run_id=run,scope='terminal captures; reconstructed checkpoint poses; '+
                ('receipt-order prefixes with recomputed local IDs and retained link decisions' if prefix else 'fresh one-pass shared matcher'),
                historical_link_decisions_reused=False,mask_witnesses=mask_witnesses,
                frames_with_mask_votes=sum(bool(f.get('part_mask_pairs')) for f in frames),
                modeled_objects=cohort['modeled_objects'],scored_frames=len(frames),
                checkpoint_frames=len(backend.keyframes),late_bound_surfaces=len(base),
                policy_sha256=sha(APP/'collab_part_groups.py'),scorer_sha256=report['evaluator_sha256'],arms=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sim_dir',type=Path)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    p.add_argument('--prefix',action='store_true',help='Replay all retained prefixes; fixed checkpoint geometry is NOT a historical pose trace')
    p.add_argument('--mask-witnesses','--part-masks',action='store_true',help='Reconstruct bounded common-mask evidence on the fixed cohort (retrospective)')
    args=p.parse_args()
    print(json.dumps(compare(args.sim_dir,args.arms,args.prefix,args.mask_witnesses),indent=2,allow_nan=False))

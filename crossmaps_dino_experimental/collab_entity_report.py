"""Bounded, read-only dashboard summary. Never read from mapping/inference."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import re
import stat


_SIMULATIONS = Path(__file__).resolve().parents[1] / 'simulation' / 'gazebo' / '.runtime'
_BOUNDARY_ARMS = ('native','earlier_same','earlier_both','all_both')


def _regular_key(path, maximum):
    s=path.lstat()
    if not stat.S_ISREG(s.st_mode) or not 0<s.st_size<=maximum:
        raise ValueError('Invalid experiment artifact')
    return (path,s.st_dev,s.st_ino,s.st_size,s.st_mtime_ns,s.st_ctime_ns)


def _mask_iou(row):
    tp,fp,fn=(row[k] for k in ('tp','fp','fn'))
    if not all(type(x) is int and 0<=x<=10**11 for x in (tp,fp,fn)):
        raise ValueError('Invalid pixel count')
    union=tp+fp+fn
    r=row['iou']
    if union==0 and r is None:return None,0
    if (not union or type(r) not in (float,int) or not math.isfinite(r)
            or not 0<=r<=1 or abs(r-tp/union)>0.000006):
        raise ValueError('Invalid mask IoU')
    return r,tp+fn


@lru_cache(maxsize=8)
def _verified_boundary_summary(art, estimator, truth, run, frames):
    # Cached by inode, size, mtime and ctime for *all three* artifacts. Do not
    # hash/parse up to 2 MiB of estimator data in each HTTP poll.
    s=json.loads(art[0].read_bytes()); frozen=json.loads(truth[0].read_bytes())
    if not (s['kind']=='offline_held_out_surface_ownership' and type(s['schema']) is int and s['schema']==1
            and s['run']==frozen['run_id']==run and frozen['estimator_cutoff_sha256']==s['digest']
            and hashlib.sha256(estimator[0].read_bytes()).hexdigest()==s['digest']
            and type(frozen['associated']) is int and frames==frozen['associated']==len(frozen['frames'])
            and type(frozen['retained']) is int and frozen['retained']==frames
            and all(type(s[k]) is int and 0<s[k]<=frames for k in ('donors','held_out_queries','eligible_captures'))
            and s['donors']+s['held_out_queries']==s['eligible_captures']):
        return None
    roles={}; truth_counts={}
    for arm in _BOUNDARY_ARMS:
        roles[arm]={}
        for key in ('furnishing','wall','floor'):
            val,seen=_mask_iou(s['roles'][arm][key])
            if truth_counts.setdefault(key,seen)!=seen:return None
            roles[arm][key]=val
    out=dict(donors=s['donors'],held_out=s['held_out_queries'],eligible=s['eligible_captures'],iou=roles)
    by_name=s.get('by_name')
    if isinstance(by_name,dict):
        native=by_name['native']; both=by_name['all_both']
        if len(native)>2048 or set(native)!=set(both):return None
        losses=0; scored=0
        for k in native:
            if k.startswith('architecture/'):continue
            before,seen=_mask_iou(native[k]); after,seen2=_mask_iou(both[k])
            if seen!=seen2:return None
            if seen>0 and before is not None and after is not None:
                scored+=1
                if before-after>0.01+1e-9:losses+=1
        out.update(regressed=losses,scored_furnishings=scored)
    return out


def projective_boundary_summary(run, frames, root=None):
    """Only read an explicit, precomputed result for the current frozen simulation."""
    if not isinstance(run,str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9]+',run):return None
    if type(frames) is not int or not 0<frames<=2048:return None
    base=(_SIMULATIONS if root is None else Path(root))/run
    try:
        if base.is_symlink():return None
        art=_regular_key(base/'projective-boundaries.json',2*1024**2)
        estimator=_regular_key(base/'probe-estimator-cutoff.json',2*1024**2)
        truth=_regular_key(base/'probe-keyframe-truth.json',2*1024**2)
        return deepcopy(_verified_boundary_summary(art,estimator,truth,run,frames))
    except (OSError,KeyError,TypeError,ValueError,AttributeError,RecursionError):
        return None


@lru_cache(maxsize=8)
def _scene_score(art, estimator, truth, run, frames):
    score = json.loads(art[0].read_bytes())
    frozen = json.loads(truth[0].read_bytes())
    if not (score['kind']=='ground_truth_scene_graph_evaluation' and type(score['schema']) is int
            and score['schema']==1 and score['run_id']==frozen['run_id']==run
            and score['retained_captures']==frames==frozen['associated']==frozen['retained']==len(frozen['frames'])
            and score['cutoff_sha256']==frozen['estimator_cutoff_sha256']==hashlib.sha256(estimator[0].read_bytes()).hexdigest()):
        return None
    def counts(row, keys):
        values = [row[key] for key in keys.split()]
        if not all(type(v) is int and 0<=v<=10**10 for v in values):
            raise ValueError('Invalid graph count')
        return values
    def shared(row):
        if row is None:
            return None
        hit,predicted,eligible=counts(row,'correct_view_pairs confirmed_same_id_view_pairs eligible_same_instance_cross_source_view_pairs')
        if hit>min(predicted,eligible):
            raise ValueError('Inconsistent identity score')
        return [hit,eligible,predicted-hit]
    def local(robots):
        if set(robots)!={'rover_a','rover_b'}:
            raise ValueError('Expected both maze rovers')
        values = [counts(row,'reacquired_disjoint_ids reacquired_transitions views_with_multiple_ids named_owned_views')
                  for row in robots.values()]
        if any(m>n or s>v for m,n,s,v in values):
            raise ValueError('Invalid continuity counts')
        return [sum(x) for x in zip(*values)]
    def terminal(row):
        n,d=counts(row,'confirmed_distinct_instances jointly_visible_instances')
        edges=row['co_observed']
        hits,possible,wrong,unknown,emitted=counts(edges,
            'distinct_true_pairs_recovered eligible_truth_pairs contradicted_edges insufficient_evidence_edges emitted_edges')
        if n>d or hits>possible or wrong+unknown>emitted:
            raise ValueError('Invalid graph score')
        return [n,d,hits,possible,wrong,unknown,emitted]
    summary = dict(native_shared=shared(score['shared_at_capture']), recorded_shared=shared(score.get('actual_scene_shared_at_capture')),
                replay_shared=shared(score['prefix_replay']['shared']), native_local=local(score['local_at_capture']),
                replay_local=local(score['prefix_replay']['local']), native_graph=terminal(score['terminal_scene_graph']),
                replay_graph=terminal(score['terminal_repaired_scene_graph']))
    revisit = score.get('atrium_revisit')
    if revisit is not None:
        eligible, = counts(revisit,'eligible_both')
        if eligible>5:raise ValueError('Invalid controlled gaps')
        actual = revisit.get('shared_retention',{}).get('actual_scene_graph')
        results = None
        if actual is not None:
            opp,before,kept,changed,lost,new,neither=counts(actual,
                'opportunities shared_before same_id_retained switched_id lost_shared new_shared shared_neither')
            if opp!=eligible or kept+changed+lost!=before or before+new+neither!=opp:
                raise ValueError('Inconsistent controlled gap score')
            results=dict(before=before,kept=kept,changed=changed,lost=lost,new=new,neither=neither)
        summary['revisit']=dict(eligible=eligible,recorded=results)
        # Only the five independently graded fixtures; do not send truth IDs or
        # capture-time decisions back to the online graph or image renderer.
        target_rows=[]
        for name,label in (('potting_crate','Potting crate'),('watering_can','Watering can'),
                           ('terracotta_0','Pot 0'),('terracotta_1','Pot 1'),('terracotta_2','Pot 2')):
            row=revisit.get('targets',{}).get('tile_atrium/'+name)
            if not row:continue
            def local_return(robot):
                branch=row.get('by_source',{}).get(robot,{})
                if branch.get('qualified') is not True:return 'gap_not_scored'
                m=branch.get('raw_local',{})
                if not all(type(m.get(k)) is bool for k in ('named_before','named_after','id_retained')):
                    return 'unknown'
                if not m['named_after']:return 'no_named_owner'
                if not m['named_before']:return 'no_prior_named_owner'
                return 'retained' if m['id_retained'] else 'switched'
            state=(row.get('shared_retention',{}).get('actual_scene_graph') or {}).get('state')
            target_rows.append(dict(name=label,a=local_return('rover_a'),b=local_return('rover_b'),
                shared=state if state in ('same_id_retained','switched_id','lost_shared','new_shared','shared_neither')
                    else 'unscored'))
        if target_rows:summary['revisit']['targets']=target_rows
    return summary


def scene_graph_score(run, frames, root=None):
    if not isinstance(run,str) or not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9]+',run):
        return None
    if type(frames) is not int or not 0<frames<=2048:
        return None
    base=(_SIMULATIONS if root is None else Path(root))/run
    try:
        if base.is_symlink():return None
        return deepcopy(_scene_score(_regular_key(base/'scene-graph-evaluation.json',1024**2),
            _regular_key(base/'probe-estimator-cutoff.json',2*1024**2),
            _regular_key(base/'probe-keyframe-truth.json',2*1024**2),run,frames))
    except (OSError,KeyError,TypeError,ValueError,AttributeError,RecursionError):
        return None


def scene_shadow(report, evidence):
    """Expose counts only, from this recording, never replay IDs into a mapper."""
    path=Path(evidence)/'scene-entity-shadow.json'
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size>32*1024:return
        s=json.loads(path.read_bytes())
        if (s['scope']!='terminal_estimated_pose_shadow' or s['policy']!='dense-plus-structural-replay-v1' or
                type(s['schema']) is not int or s['schema']!=1 or
                not (s['run_id']==report['run_id']==report['benchmark']['run_id']) or
                type(s['captures']) is not int or s['captures']!=report['coverage']['associated']):return
        out={}
        for mode in ('confirmed','including_provisional'):
            row=s['results'][mode]; counts={}
            for key in ('furnishing','wall','floor'):
                f=row['typed_recall_by_family'][key]
                if type(f['recovered']) is not int or type(f['visible']) is not int or not 0<=f['recovered']<=f['visible']:return
                counts[key]=[f['recovered'],f['visible']]
            total=row['predictions'];n=sum(x[0] for x in counts.values())
            if type(total) is not int or not (0<=n==row['typed_unique']<=total):return
            out[mode]=dict(groups=total,unique=n,counts=counts)
        g=s.get('registration',{})
        if (isinstance(g,dict) and type(g.get('healthy')) is bool and type(g.get('supporting_pairs')) is int and
                type(g.get('distinct_pairs')) is int and 0<=g['supporting_pairs']<=g['distinct_pairs']):
            out['registration']={k:g[k] for k in ('healthy','supporting_pairs','distinct_pairs')}
        report['scene_entity_shadow']=out
    except (OSError,KeyError,ValueError,TypeError,AttributeError):
        pass  # Optional independent metric: don't invalidate the original one.


def physical_terminal_summary(data, run, frames):
    """Optional, bounded display of the actual graph; old or mismatched samples have no row."""
    try:
        if (data['kind']!='actual_frozen_terminal_shared_id_graph' or data['run']!=run or
                type(data['captures']) is not int or data['captures']!=frames):return None
        counts={}
        for family in ('furnishing','wall','floor'):
            row=data['by_role'][family]; correct,visible=row['correct'],row['jointly_visible']
            if type(correct) is not int or type(visible) is not int or not 0<=correct<=visible:return None
            counts[family]=[correct,visible]
        metrics={k:data[k] for k in ('effective_links','excess_confirmed_ids','wrong_links','mixed_endpoint_links','unscored_links')}
        if not all(type(n) is int and 0<=n<=metrics['effective_links'] for n in metrics.values()):return None
        if sum(row[0] for row in counts.values())>metrics['effective_links']:return None
        out=dict(counts=counts,**metrics)
        cams=data.get('camera_masks')
        if isinstance(cams,dict):
            names=('furnishing','wall','floor')
            vis=cams.get('jointly_visible'); rec=cams.get('recovered')
            unknown=cams.get('ambiguous_or_insufficient'); wrong=cams.get('wrong_bilateral')
            if (isinstance(vis,dict) and isinstance(rec,dict) and type(cams.get('captures')) is int
                    and cams['captures']==data['captures'] and all(type(vis.get(k)) is int and vis[k]==counts[k][1] and
                    type(rec.get(k)) is int and 0<=rec[k]<=vis[k] for k in names) and
                    type(unknown) is int and type(wrong) is int and min(unknown,wrong)>=0 and
                    sum(rec[k] for k in names)+unknown+wrong<=metrics['effective_links']):
                out['camera_masks']=dict(recovered={k:rec[k] for k in names},wrong=wrong,unscored=unknown)
        stages=data.get('furnishing_misses')
        if isinstance(stages,dict):
            values={k:stages.get(k) for k in ('no_bilateral_segment','no_bilateral_owner','no_repeated_owner','repeated_unlinked')}
            if all(type(v) is int and v>=0 for v in values.values()) and sum(values.values())==counts['furnishing'][1]-counts['furnishing'][0]:
                out['furnishing_misses']=values
        return out
    except (TypeError,KeyError):
        return None


def attach_entity_score(report, evidence):
    if isinstance(report,dict):
        report.pop('projective_boundaries',None)  # do not trust a copied or superseded report
        report.pop('scene_graph_score',None)
    if (not report or report.get('terminal_sample') is not True or not report.get('run_id')
            or report.get('status') != 'ready' or report.get('entity_sample_error')
            or (report.get('benchmark') or {}).get('status') != 'completed'
            or report['benchmark'].get('scenario_id') != 'rendezvous_maze_v1'):
        return
    scene_shadow(report,evidence)
    if report['benchmark'].get('run_id')==report['run_id']:
        boundary=projective_boundary_summary(report['run_id'],(report.get('coverage') or {}).get('associated'))
        if boundary is not None:report['projective_boundaries']=boundary
        if Path(evidence).parent.name=='benchmark-'+report['run_id']:
            graph=scene_graph_score(report['run_id'],(report.get('coverage') or {}).get('associated'))
            if graph is not None:report['scene_graph_score']=graph
    target = Path(evidence) / 'entity-evaluation.json'
    try:
        if target.is_symlink() or target.stat().st_size > 512*1024 or not target.is_file():
            raise ValueError('Invalid entity score file')
        score = json.loads(target.read_text())
        if (type(score['schema']) is not int or score['schema'] != 1 or score['run_id'] != report['run_id'] or score['status'] != 'ready'
                or report['benchmark'].get('run_id') != report['run_id'] or score['identity_source'] != 'terminal'
                or score.get('local_identity_source') == 'counterfactual_overrides'
                or type(score['frames']) is not int or score['scope'] != 'sparse_retained_support' or score['frames'] != report['coverage']['associated']
                or set(score['local']) != {'rover_a','rover_b'}):
            raise ValueError('Entity sample does not match this terminal pose evaluation')
        # Detailed per-object tables stay with the recording, not in every HTTP poll.
        local = {r:{k:row.get(k) for k in ('visible_object_views','detected_object_views','entity_object_views',
                                            'entity_view_recall','object_view_recall')} for r,row in score['local'].items()}
        for r,row in local.items():
            assoc = score['local'][r]['entity_identity']
            row.update(pair_precision=assoc['pair_precision'], pair_recall=assoc['pair_recall'])
        shared = {k:score['collaborative'][k] for k in ('shared_visible_objects','recovered_shared_visible_objects',
                        'correct_links','wrong_links','structure_only_links','unscored_links')}
        for k in ('both_rovers_segment_support', 'both_rovers_entity_support'):
            if k in score['collaborative']:
                shared[k] = score['collaborative'][k]
        for row in (*local.values(), shared):
            for name, number in row.items():
                if name in ('entity_view_recall','object_view_recall','pair_precision','pair_recall'):
                    valid = number is None or (type(number) in (int,float) and math.isfinite(number) and 0 <= number <= 1)
                else:
                    valid = type(number) is int and number >= 0
                if not valid:
                    raise ValueError('Invalid entity evaluation metric: ' + name)
        # Keep proposal quality separate from object recovery; historical scores
        # lack this field and must not silently turn into zero proposals.
        if 'current_proposals' in score['collaborative']:
            p = score['collaborative']['current_proposals']
            counts = {k:p[k] for k in ('correct','wrong','structure_only','unscored')}
            if not all(type(v) is int and v >= 0 for v in counts.values()):
                raise ValueError('Invalid current proposal counts')
            shared['current_proposals'] = counts
        report['entity_accuracy'] = dict(status='ready', frames=score['frames'], identity_source=score['identity_source'],
                                         local=local, collaborative=shared)
        physical=physical_terminal_summary(score.get('physical_terminal'),score['run_id'],score['frames'])
        if physical is not None:
            report['entity_accuracy']['physical_terminal']=physical
            parts=score.get('measured_part_shadow')
            if isinstance(parts,dict) and parts.get('scope')=='causal_parts_not_canonical':
                nums={k:parts.get(k) for k in ('native','visible','additional','clean_additional','union',
                                               'proposals','redundant','spill','unscored')}
                if (all(type(n) is int and n>=0 for n in nums.values()) and
                        [nums['native'],nums['visible']]==physical['counts']['furnishing'] and
                        nums['clean_additional']<=nums['additional'] and nums['native']+nums['additional']==nums['union']<=nums['visible']
                        and max(nums['additional']+nums['redundant']+nums['unscored'],nums['spill'])<=nums['proposals']):
                    report['entity_accuracy']['measured_part_shadow']=nums
        candidate = score.get('part_shadow')
        if isinstance(candidate,dict) and all(isinstance(candidate.get(a),dict) for a in ('baseline','guarded')):
            shadow = {arm:{k:candidate[arm].get(k) for k in ('correct_links','wrong_links',
                       'correct_pairs','predicted_same_pairs','true_same_pairs')} for arm in ('baseline','guarded')}
            if all(type(v) is int and v >= 0 for row in shadow.values() for v in row.values()) and all(
                    row['correct_pairs'] <= min(row['true_same_pairs'],row['predicted_same_pairs']) for row in shadow.values()):
                report['entity_accuracy']['part_shadow'] = shadow
        candidate = score.get('part_link_shadow')
        modes = ('baseline','symmetric','anchor','additive')
        if isinstance(candidate,dict) and all(isinstance(candidate.get(a),dict) for a in modes):
            if isinstance(candidate.get('layered'),dict):
                modes+=('layered',)
            links = {a:{k:candidate[a].get(k) for k in ('recovered_shared_visible_objects','shared_visible_objects',
                        'wrong_links','structure_only_links','unscored_links','spill_links')} for a in modes}
            if all(type(v) is int and v>=0 for row in links.values() for v in row.values()) and all(
                row['recovered_shared_visible_objects'] <= row['shared_visible_objects'] == shared['shared_visible_objects'] for row in links.values()):
                report['entity_accuracy']['part_link_shadow'] = links
        review=score.get('part_reviews')
        if isinstance(review,dict) and isinstance(review.get('items'),list) and (
                type(review.get('supported_count')) is int and 0<=len(review['items'])<=12
                and len(review['items'])<=review['supported_count'] and review.get('parent_basis') in ('route_end','pooled_replay')):
            cards=[]
            for item in review['items']:
                members=item.get('members') if isinstance(item,dict) else None
                if not isinstance(members,list) or len(members)!=2 or type(item.get('parents_linked')) is not bool:continue
                if not all(isinstance(m,dict) and all(isinstance(m.get(k),str) and 0<len(m[k])<=128
                           for k in ('robot_id','local_segment_id','session_id','parent_uid')) for m in members):continue
                cards.append(dict(parents_linked=item['parents_linked'],members=[{k:m[k] for k in
                    ('robot_id','session_id','local_segment_id','parent_uid')} for m in members]))
            report['entity_accuracy']['part_reviews']=dict(supported_count=review['supported_count'],
                                                       parent_basis=review['parent_basis'],items=cards)
    except FileNotFoundError:
        pass
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        report['entity_accuracy'] = dict(status='unavailable', reason=str(exc)[:240])

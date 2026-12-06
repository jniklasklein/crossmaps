"""Side-by-side renderer-exclusion checks for independently witnessed part IDs.

The source-only arm never reads native cross-rover links; it retracts parts if
their real measured pixels collide with already-owned pixels. Terminal arm is
an explicit counterfactual, not a claim about native decision timing.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import cv2
import numpy as np

from shadow_dense_owner_binding import projected
from replay_part_links import load_inputs
from replay_part_groups import graph
from score_rendezvous_registration import terminal_backend
from stream_measured_parts import grade,grade_inputs,stream


def colliders(flat,owners,shape):
    if len(flat)<12:return set()
    h,w=shape;y,x=np.divmod(flat,w)
    y0,y1,x0,x1=y.min(),y.max()+1,x.min(),x.max()+1
    inside=np.zeros((y1-y0,x1-x0),bool);inside[y-y0,x-x0]=1
    hits=set()
    for eid,points in owners.items():
        py,px=np.divmod(points,w)
        sel=(py>=y0)&(py<y1)&(px>=x0)&(px<x1)
        if sel.sum()<8:continue
        ry,rx=py[sel]-y0,px[sel]-x0
        ok=inside[ry,rx]
        if ok.sum()<8:continue
        image=np.ones(inside.shape,np.uint8);image[ry[ok],rx[ok]]=0
        # Only nearby dense pixels in the measured footprint, not convex-hull
        # fills. A parent may be much larger than the arriving measured part.
        if (cv2.distanceTransform(image,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[inside]<=2.5).mean()>=.32:hits.add(eid)
    return hits


def first_blocked(hist,threshold):
    return min((sorted(set(times))[threshold-1] for times in hist.values() if len(set(times))>=threshold),
               default=None)


def owner_steps(folder, frame_ids):
    """Validate ownership deltas independently, never substitute terminal owners."""
    from collab_replay_cutoff import NAME,LIMIT
    frozen=json.loads((folder/'probe-keyframe-truth.json').read_bytes())
    digest=frozen.get('estimator_cutoff_sha256')
    if digest is None:return None,'no_digest_bound_native_owner_history'
    f=folder/NAME
    if not f.is_file() or f.is_symlink() or f.stat().st_size>LIMIT:return None,'cutoff_unavailable'
    b=f.read_bytes()
    if hashlib.sha256(b).hexdigest()!=digest:return None,'cutoff_digest_mismatch'
    g=json.loads(b);history=g.get('native_owner_history')
    if (g.get('schema')!=1 or g.get('kind')!='terminal_estimator_geometry' or g.get('run_id')!=folder.name or
            g.get('manually_edited') is not False or set(g.get('frames',{}))!=set(frame_ids)):
        return None,'wrong_cutoff_cohort'
    if not isinstance(history,dict) or history.get('kind')!='post_capture_confirmed_owners_v1':
        return None,'no_complete_native_owner_history'
    steps=history.get('steps')
    if (not isinstance(steps,list) or not 0<len(steps)==len(frame_ids)<=2048 or len(set(frame_ids))!=len(frame_ids)
            or any(not isinstance(s,list) or len(s)!=2 or s[0]!=fid or not isinstance(s[1],list)
                   for s,fid in zip(steps,frame_ids))):
        return None,'incomplete_or_reordered_owner_history'
    changes=0;active={}
    for _,delta in steps:
        changes+=len(delta);seen=set()
        if changes>16384:return None,'oversized_owner_history'
        for row in delta:
            if not isinstance(row,list) or len(row)!=2:return None,'invalid_owner_change'
            u,v=row
            if (not isinstance(u,str) or not 0<len(u)<=128 or u in seen or
                    (v is not None and (not isinstance(v,str) or not 0<len(v)<=128)) or active.get(u)==v):
                return None,'invalid_owner_change'
            seen.add(u)
            if v is None:active.pop(u)
            else:active[u]=v
    return steps,None


def active_veto(steps, decisions, contacts, threshold=1):
    """Replay post-capture deltas: withdrawing native IDs can re-expose a part."""
    by_time=defaultdict(list);facts=defaultdict(list);blocked_uids=defaultdict(set)
    for event in decisions:by_time[event['at_capture']-1].append(event)
    for member,owners in contacts.items():
        for uid,times in owners.items():
            obs=sorted(set(times))
            if len(obs)>=threshold:facts[obs[threshold-1]].append((member,uid))
    active=set();pred=set();previous={};summary=Counter();ever={};trace=[];shown=set()
    for n,(fid,delta) in enumerate(steps):
        for uid,gid in delta:
            if gid is None:active.discard(uid)
            else:active.add(uid)
        for member,uid in facts[n]:blocked_uids[member].add(uid)
        for e in by_time[n]:
            if e['at_frame']!=fid:raise ValueError('Part decision and native history disagree on capture order')
            pair=tuple(e['parts'])
            if e['state']=='retracted':pred.discard(pair)
            elif e['state']=='witnessed':pred.add(pair)
            else:raise ValueError('Invalid part decision')
        curr={p:('hidden' if any(active.intersection(blocked_uids[u]) for u in p) else 'shown') for p in pred}
        for p in sorted(previous.keys()|curr.keys()):
            old,new=previous.get(p,'inactive'),curr.get(p,'inactive')
            if old==new:continue
            summary[old+'_to_'+new]+=1
            if len(trace)<1024:trace.append(dict(frame=fid,capture=n+1,pair=p,was=old,now=new))
        shown={p for p,state in curr.items() if state=='shown'}
        for p in sorted(shown):ever.setdefault(p,n+1)
        previous=curr
    return shown,dict(available=True,threshold=threshold,transitions=dict(summary),ever_visible=len(ever),
        final_hidden=len(pred)-len(shown),final_visible=len(shown),sampled_transitions=trace,
        first_shown=[dict(pair=p,capture=t) for p,t in ever.items()],
        trace_truncated=sum(summary.values())>len(trace))


def arm_metrics(rows,baseline):
    targets=Counter(label for row in rows if row['outcome']=='correct_furnishing' for label in row['targets'][:1])
    clean={row['targets'][0] for row in rows if row['outcome']=='correct_furnishing' and
           not(row['neighbor_spill'] or row['conflicting_track'])}
    new=set(targets)-baseline
    return dict(retained=len(rows),outcomes=dict(Counter(r['outcome'] for r in rows)),
                neighbor_spill_links=sum(r['neighbor_spill'] for r in rows),conflicting_label_tracks=sum(r['conflicting_track'] for r in rows),
                both_pixel_majorities_agree_with_correct_furnishing=(sum(r['outcome']=='correct_furnishing' and all(
                    v['physical_majority']==r['targets'][0] for v in r['measured_source_pixel_votes']) for r in rows)
                    if all('measured_source_pixel_votes' in r for r in rows) else None),
                distinct_new=sorted(new),clean_new=sorted(clean-baseline),union=len(baseline|set(targets)),
                excess_furnishing_ids_vs_union=sum(targets.values())-len(new),
                part_ids_on_native_targets=sum(targets[t] for t in baseline),excess_part_ids_on_new_targets=sum(targets[t]-1 for t in new),
                pot_and_atrium={k:v for k,v in sorted(targets.items()) if k.startswith('tile_atrium/')})


def native_prefix_grade(steps,cohort,episodes):
    """Evaluation only: did a *then-active* native group already grade as this object?"""
    from score_entities import classify,uid
    rows=defaultdict(list);queries=defaultdict(list)
    for row in cohort['rows']:
        if row['raw_eid'] is not None:rows[row['frame']].append(row)
    for item in episodes:queries[item['capture']].append(item)
    counts=defaultdict(Counter);total=Counter();robots={};active={}
    for n,(fid,delta) in enumerate(steps,1):
        for row in rows[fid]:
            u=uid('entity',row['robot'],row['session'],str(row['raw_eid']))
            pts,cnt=cohort['point_votes'][fid,row['raw_sid']]
            counts[u].update(pts);total[u]+=cnt;robots[u]=row['robot']
        for u,g in delta:
            if g is None:active.pop(u,None)
            else:active[u]=g
        if n not in queries:continue
        groups=defaultdict(list);native=defaultdict(list)
        for u,g in active.items():groups[g].append(u)
        for g,uu in groups.items():
            if {robots.get(u) for u in uu}!={'rover_a','rover_b'}:continue
            labels={classify(counts[u],total[u])[0] for u in uu}
            if len(labels)==1 and None not in labels:native[next(iter(labels))].append(g)
        for item in queries[n]:
            pred=item['at_first_display'];target=pred['targets'][0]
            item['same_object_already_supported_by_native_raw_pixels']=(sorted(native[target])
                if pred['outcome']=='correct_furnishing' else None)


def run(path,original,base):
    backend,frames,_=load_inputs(path)
    if (base and not (base['run']==path.name and base['captures']==len(frames))) or (original and
            (original['run']!=path.name or original['captures']!=len(frames))):
        raise ValueError('Different cohorts')
    # Chronological head has no access to later confirmed native owners.
    keys=('id','robot_id','session_id','source_id','seq','stamp_ns','rgb','depth','K','T_local_camera',
          'global_descriptor','feature_space_id','_view_thumbnail','points_camera','colors')
    events=[]
    accepted,log,stats,witness=stream([{k:f[k] for k in keys if k in f} for f in frames],on_decision=events.append)
    from score_dense_links import label_run
    judge=grade_inputs(label_run(path,physical_surfaces=True))
    cohort=None
    if base is None:
        from score_entities import load_cohort
        from score_recorded_shared_ids import summarize
        snap=json.loads((path/'probe-keyframe-truth.json').read_bytes())['identity_snapshot']
        ids={(f,str(s)):e for f,s,e in snap['inferred_memberships']}
        cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in frames})
        base=dict(run=path.name,captures=len(frames),control_sample='actual',results={'control':summarize(cohort,snap,ids,True)})
    baseline=set(base['results']['control']['furnishings']['recovered_names'])
    if not original:original=grade(path,frames,accepted,log,stats,witness,base,judge)
    expected={tuple(r['parts']):r for r in original['links']}
    if (set(expected)!=set(accepted) or any(expected[k]['witnesses']!=witness[k] or
            expected[k]['first_confirmed_capture_number']!=n+1 for k,n in accepted.items())):
        raise ValueError('Changed part predictions, witness provenance or timing')
    if base['control_sample']=='actual':
        snap=json.loads((path/'probe-keyframe-truth.json').read_bytes())['identity_snapshot']
        ids={(f,str(s)):e for f,s,e in snap['inferred_memberships']}
    elif base['control_sample']=='reconstructed_furnishing_control':
        from score_local_segmentation import replay_sources
        frames=replay_sources(frames,{'boundaries','floor','compact','reacquisition'})
        b=terminal_backend(backend,frames,dict(backend.config,rendezvous_registration=True,structural_floor=True,
                  object_rgbd_certificates=True,compact_part_links=True,registered_held_view=True))
        b._optimize();b._update_entities();snap=graph(b,path.name,'combined_furnishing_control')
        ids=dict(b.inferred_memberships)
    else:raise ValueError('Unknown native reference')
    occupied={m['id'] for g in snap['global_entities'] if len(g['members'])>1 for m in g['members']}
    needed=defaultdict(list); histories={a:defaultdict(lambda:defaultdict(list)) for a in ('source','terminal')}
    # Fetch footprints only for links in the evaluation set: collision facts
    # are pair-independent and never feed back into the matching head.
    for k in {u for event in events for u in event['parts']}:
        for fid,flat in log[k]:needed[fid].append((k,flat))
    for n,f in enumerate(frames):
        fid=f['id']
        if fid not in needed:continue
        raw=projected(f,{})
        known={u:p for u,p in projected(f,ids).items() if u in occupied}
        shape=f['depth'][::4,::4].shape
        for k,flat in needed[fid]:
            for name,owners in [('source',raw),('terminal',known)]:
                for eid in colliders(flat,owners,shape):histories[name][k][eid].append(n)
    results={'no_exclusion':arm_metrics(list(expected.values()),baseline)}
    steps,reason=owner_steps(path,[f['id'] for f in frames])
    provenance={}
    if steps is not None:
        provenance['estimator_cutoff_sha256']=json.loads((path/'probe-keyframe-truth.json').read_bytes())['estimator_cutoff_sha256']
        provenance['frame_ids_sha256']=hashlib.sha256('\n'.join(sorted(f['id'] for f in frames)).encode()).hexdigest()
    if base['control_sample']!='actual':steps=None;reason='native_reference_is_reconstructed'
    if steps is None:results['causal_native_active']=dict(available=False,reason=reason)
    else:
        shown,detail=active_veto(steps,events,histories['source'],1)
        if not shown.issubset(expected):raise ValueError('A retracted part leaked into the terminal display')
        ordered=[f['id'] for f in frames]
        for episode in detail['first_shown']:
            episode['at_first_display']=judge(*episode['pair'],log,set(ordered[:episode['capture']]))
        if cohort is None:
            from score_entities import load_cohort
            cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in frames})
        native_prefix_grade(steps,cohort,detail['first_shown'])
        results['causal_native_active']=dict(**detail,**arm_metrics([expected[p] for p in sorted(shown)],baseline))
    for name,threshold in [('source',1),('source',2),('terminal',1),('terminal',2)]:
        kept=[];pre=after=0;on=[]
        for pair,initial in accepted.items():
            blocked=[first_blocked(histories[name][u],threshold) for u in pair]
            block=min((t for t in blocked if t is not None),default=None)
            if block is None:kept.append(expected[pair])
            elif block<=initial:pre+=1
            else:after+=1
            if block is None or block>initial:on.append(initial+1)
        results[name+'_'+str(threshold)]=dict(**arm_metrics(kept,baseline),
                blocked_before_or_at_acceptance=pre,retracted_after_acceptance=after,ever_eligible_for_display=len(on))
    return dict(run=path.name,captures=len(frames),native_control=base['control_sample'],native_distinct=len(baseline),
                comment='source arms use chronological raw native owners; terminal arms know final native links and delayed memberships. No canonical IDs merged.',
                part_head=original,results=results,**provenance)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--original',type=Path,
                help='Optional frozen same-cohort head report. Default: predict and grade the head and both vetoes.')
    p.add_argument('--baseline',type=Path,help='Optional saved reference, otherwise score actual frozen native decisions')
    p.add_argument('--output',type=Path);a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Fresh path outside recordings required')
    cv2.setNumThreads(1);rep=json.dumps(run(a.run,json.loads(a.original.read_bytes()) if a.original else None,json.loads(a.baseline.read_bytes()) if a.baseline else None),indent=2,allow_nan=False)
    if a.output:
        with a.output.open('x') as dest:dest.write(rep+'\n')
    else:print(rep)

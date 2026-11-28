"""Read-only revision-policy trials using original RGB-D fits and chronological captures.

Run using the simulation Python, with explicit recording and matching Gazebo run
directories. Prints JSON. The seed is an intervention, never an operator pin.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

if __package__:
    from .rescore_graph import Backend, load_truth, relative_errors
    from .appearance_audit import stress
else:
    from rescore_graph import Backend, load_truth, relative_errors
    from appearance_audit import stress
from collab_geometry import verify_rgbd, pose_delta
from collab_provisional import quality_summary


def clean_loop(edge):
    """Strip all decisions that may be consequences of later evidence."""
    fields = ('id','kind','source','target','source_frame','target_frame','source_session',
              'target_session','T_target_source','T_targetcamera_sourcecamera',
              'T_targetlocal_sourcelocal','translation_sigma','rotation_sigma',
              'verification_quality','matcher','provenance')
    return {**{k: edge[k] for k in fields if k in edge}, 'state':'verified',
            'active':False,'corroborations':1}


def stamp(frames, e):
    return max(frames[e[s]]['stamp_ns'] for s in ('source_frame','target_frame'))


def inside(frames, e, window):
    return all(window['start_ns'] <= frames[e[s]]['stamp_ns'] <= window['end_ns']
               for s in ('source_frame','target_frame'))


def replay_decisions(frames, edges, sessions, seed, decider):
    ordered=sorted(edges,key=lambda k:(stamp(frames,edges[k]),k))
    if not ordered or ordered[0]!=seed:
        raise ValueError('Intervention requires the first eligible edge as the seed')
    loops, timeline, prior, selected={},[],None,set()
    for k in ordered:
        row=clean_loop(edges[k])
        if k==seed: selected.add(k)
        cutoff=stamp(frames,row)
        loops[k]=row
        for i,e in loops.items():
            e['active']=i in selected
            e['state']='accepted' if e['active'] else 'verified'
        # The detached backend also carries optimized final poses. Only raw local
        # odometry + capture identity is a legitimate online input here.
        visible={i:{n:f[n] for n in ('id','robot_id','source_id','stamp_ns','T_local_camera') if n in f}
                 for i,f in frames.items() if f['stamp_ns']<=cutoff}
        decision=decider(visible,loops,sessions,prior)
        if decision['action']=='withdraw':
            selected=set()
        elif decision['action']=='switch':
            selected=set(decision['selected'])
        elif decision['action']!='keep':
            raise ValueError('Unknown decision')
        if not selected.issubset(loops):
            raise ValueError('Unknown selected loop')
        timeline.append(dict(capture_ns=cutoff,action=decision['action'],selected=sorted(selected),
                             reason=decision.get('reason')))
        prior=decision
    return timeline


def rerun_verifier(backend,e,kind):
    # Perturb the same physical camera (B), regardless of the stored edge direction.
    a,b=(backend.keyframes[e[k]] for k in ('source_frame','target_frame'))
    a=stress(a,kind) if a['robot_id']=='rover_b' else a
    b=stress(b,kind) if b['robot_id']=='rover_b' else b
    v=verify_rgbd(a,b,min_inliers=backend.config['min_visual_inliers'],
                  min_overlap=backend.config['min_overlap'],max_rmse=backend.config['max_registration_rmse'])
    if not v['ok']:
        return None
    m=v['T_target_source']
    local=b['T_local_camera']@m@np.linalg.inv(a['T_local_camera'])
    measurement=(np.linalg.inv(backend.submaps[e['target']]['T_local_submap'])@local
                 @backend.submaps[e['source']]['T_local_submap'])
    return dict(clean_loop(e),T_target_source=measurement,T_targetcamera_sourcecamera=m,
                T_targetlocal_sourcelocal=local,translation_sigma=v['translation_sigma'],
                rotation_sigma=v['rotation_sigma'],verification_quality=quality_summary(v),
                matcher=v.get('matcher'),provenance='rgbd_'+v.get('seed_method','depth_ransac'))


def run(recording,sim):
    from collab_revision import decide_revision
    report=json.loads((recording/'evidence/evaluation.json').read_text())
    if report['run_id']!=sim.name or report['status']!='ready' or report['coverage']['associated']==0:
        raise ValueError('Require a matching scored simulation')
    benchmark=report.get('benchmark')
    if benchmark and (benchmark['status']!='completed' or not benchmark['complete_telemetry']
                      or not benchmark['protocol_clean'] or benchmark['run_id']!=sim.name):
        raise ValueError('Incomplete or contaminated trial')
    backend=Backend.replay(recording/'evidence')
    if backend.store_dir is not None or len(backend.sessions)!=2 or any(
            e['kind'] not in ('odometry','loop') or e.get('operator_decision')
            for e in backend.constraints.values()):
        raise ValueError('Requires detached two-source benchmark, no operator decisions or external anchors')
    frames=backend.keyframes
    loops={k:clean_loop(e) for k,e in backend.constraints.items() if e['kind']=='loop'}
    original_active=[k for k in loops if backend.constraints[k]['active']]
    order=sorted(loops,key=lambda k:(stamp(frames,loops[k]),k))
    seed=order[0]
    if benchmark:
        neg=next(w for w in benchmark['windows'] if w['kind']=='alias_negative')
        meet=[w for w in benchmark['windows'] if w['kind']=='rendezvous']
        planted=[k for k in order if inside(frames,loops[k],neg)]
        if not planted or len(planted)!=neg['counts']['verified'] or neg['counts']['wrong_verified']!=len(planted):
            raise ValueError('Cannot establish wrong first edge from independently scored separate-room hold')
        seed=planted[0]
    elif (report['loops']['accepted_correct']!=len(loops) or len(original_active)!=len(loops)
          or report['loops']['accepted_evaluated']!=len(loops)):
        raise ValueError('Ordinary stability control requires unambiguous GT-positive recorded loops')
    modes=['original'] if benchmark else ['original','exposure','foreground']
    arms={}
    for kind in modes:
        measurements={}
        eligible=order[order.index(seed):]  # nothing before the deliberate intervention is used as evidence
        for k in eligible:
            e=loops[k]
            val=e if k==seed or kind=='original' else rerun_verifier(backend,e,kind)
            if val is not None: measurements[k]=val
        stages=replay_decisions(frames,measurements,tuple(backend.sessions),seed,decide_revision)
        changes=[{'at_capture_s':t['capture_ns']*1e-9,'action':t['action'],'reason':t['reason'],
                  'since_seed_sim_s':(t['capture_ns']-stages[0]['capture_ns'])*1e-9,
                  'selected_count':len(t['selected'])} for t in stages if t['action']!='keep']
        arm=dict(seed=seed,omitted_before_seed=len(loops)-len(eligible),non_seed_pairs_attempted=len(eligible)-1,non_seed_verified=len(measurements)-1,
                 changes=changes,final_selected=stages[-1]['selected'],
                 original_seed_survived=seed in stages[-1]['selected'])
        if benchmark:
            # Only now, after all decisions, associate scored poses. Production solver is
            # held fixed; poses after a prefix propagate via local odometry only.
            truth,scope,_=load_truth(sim,backend,'tail')
            def evaluate(ids):
                for k in loops: backend.constraints[k]['active']=k in ids
                backend._optimize()
                return relative_errors(backend,truth,meet[-1])
            samples={}
            for name,stop in [('seed',stages[0]['capture_ns']),('first_gallery_end',meet[0]['end_ns']),
                              ('before_return',meet[-1]['start_ns']-1),('finish',meet[-1]['end_ns'])]:
                visible=[s for s in stages if s['capture_ns']<=stop]
                ids=visible[-1]['selected'] if visible else []
                samples[name]=dict(cutoff_ns=stop,selected=ids,return_pose=evaluate(ids))
            arm.update(cuts=samples,truth_scope=scope,truth_frames=len(truth),original_final_return=evaluate(original_active))
            final=samples['finish']['return_pose']
            arm['return_result']=('unmerged' if not samples['finish']['selected'] else 'unscored'
                if not final['pairs'] else 'within_pose_tolerance'
                if final['translation_rmse_m']<=.10 and final['rotation_rmse_deg']<=5 else 'outside_pose_tolerance')
        else:
            # Even if a perturbation yields a verified fit, its original GT label
            # is NOT transferable. Score continuity relative to the actual seed.
            offsets=[]
            for k,e in measurements.items():
                if k!=seed:
                    d,r=pose_delta(e['T_targetcamera_sourcecamera'],loops[k]['T_targetcamera_sourcecamera'])
                    offsets.append([float(d),float(np.degrees(r))])
            arm['max_fit_change_vs_original_m_deg']=np.max(offsets,axis=0).tolist() if offsets else None
        arms[kind]=arm
    path={}
    for src in backend.sessions.values():
        track=[frames[k] for k in src['keyframe_ids']]
        p=np.stack([f['T_local_camera'][:3,3] for f in track])
        path[src['robot_id']]=dict(retained=len(p),local_camera_path_m=float(np.linalg.norm(np.diff(p,axis=0),axis=1).sum()),
            capture_span_s=(track[-1]['stamp_ns']-track[0]['stamp_ns'])*1e-9)
    scores=[backend.candidates[k]['score'] for k in original_active if k in backend.candidates]
    return dict(schema=1,run_id=sim.name,recording=recording.name,case='wrong_initial_merge' if benchmark else 'correct_initial_merge',
                checkpoint_activity=dict(active_loops=len(original_active),checked_for_operator_pins=True,
                  retained_active_candidate_score_range=[min(scores),max(scores)] if scores else None,
                  active_measurement_matchers=dict(Counter(loops[k].get('matcher','unknown') for k in original_active))),
                original_frozen_summary={k:report[k] for k in ('coverage','shared','loops')},
                local_retained_motion=path,arms=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',type=Path)
    p.add_argument('sim',type=Path)
    args=p.parse_args()
    print(json.dumps(run(args.recording,args.sim),indent=2,allow_nan=False))

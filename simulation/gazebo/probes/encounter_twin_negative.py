"""Cold dual-arm negative control: separate but geometrically similar painted rooms.

Read only source camera data/measurements from an independently archived full
run; never initialize with its map, links or transforms. Judge appearance-alias
activation during the explicitly separate-room hold *after* completing ingest.
The historical rolling truth tail scores the return only; don't claim it grades
every proposed edge in this trial.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import numpy as np

from encounter_repair_trial import FLAG, backend_receipt, material_events, retry_receipts, sha
from collab_backend import Backend
from collab_config import load_config
from collab_shared_ids import effective_shared_roster
from rescore_graph import load_truth, relative_errors


SOURCE = ('robot_id','session_id','seq','stamp_ns','rgb_stamp_ns','T_local_camera','T_camera_base',
          'K','rgb','depth','points_camera','colors','global_descriptor','pose_quality',
          'calibration_id','feature_space_id','capture_dino_version','part_mask_pairs','surfaces','received_monotonic')


def run(recording,sim,config,enable,appearance_veto=False,legacy_complete=False,strict_retry=False):
    code=backend_receipt()
    ref=json.loads((recording/'evidence/evaluation.json').read_bytes())
    old=Backend.replay(recording/'evidence')
    before_terminal_flag=('terminal_sample' not in ref and legacy_complete and ref['status']=='ready'
                          and ref['coverage']['associated']==len(old.keyframes))
    if (ref['run_id']!=sim.name or ref['benchmark'].get('status')!='completed' or
        (ref.get('terminal_sample') is not True and not before_terminal_flag) or
        not ref['benchmark'].get('complete_telemetry') or not ref['benchmark'].get('protocol_clean') or
        ref['coverage']['keyframes']!=len(old.keyframes) or ref['coverage']['missing'] or
        any(e.get('operator_decision') for e in old.constraints.values())):
        raise ValueError('Require a full frozen original recording without operator intervention')
    h=hashlib.sha256()
    cfg=load_config(config)['backend']
    if cfg.get(FLAG) or cfg['shadow_mode']:raise ValueError('Require stock auto config')
    if cfg.get('material_contradiction_veto'):raise ValueError('Require default-off color veto')
    if strict_retry and (not enable or cfg.get('encounter_strict_retry')):raise ValueError('Strict retry needs encounter treatment only')
    b=Backend(config={**cfg,**({FLAG:True} if enable else {}),
                      **({'encounter_strict_retry':True} if strict_retry else {}),
                      **({'material_contradiction_veto':True} if appearance_veto else {})})
    if bool(b.config.get('material_contradiction_veto'))!=appearance_veto:raise ValueError('Wrong material veto flag')
    stamps=[]; decisions=[]; checked={}
    frames=sorted(old.keyframes.values(), key=lambda f:(f['stamp_ns'],f['robot_id'],f['id']))
    for f in frames:
        h.update(bytes.fromhex(sha(recording/'evidence'/f"frame-{f['id']}.npz")))
        b.ingest({k:f[k] for k in SOURCE if k in f})
        material_events(b,checked)
        stamps.append(f['stamp_ns'])
        loops=[k for k,e in b.constraints.items() if e['kind']=='loop' and e['active']]
        sessions={r:b.sessions[s]['session_id'] for r,s in b.robots.items()}
        groups=effective_shared_roster(b.scene_inputs(),sessions)
        decisions.append((loops,len(groups)))
    # Only now open the route annotations and align independent poses to the
    # final-return captures. Prefix windows are labels, not initialization.
    windows=ref['benchmark']['windows']; negative,=[w for w in windows if w['kind']=='alias_negative']
    return_hold=[w for w in windows if w['kind']=='rendezvous'][-1]
    if max(stamps)>return_hold['end_ns']:raise ValueError('Unexpected evidence after frozen trial finish')
    def at(w):
        indexes=[i for i,t in enumerate(stamps) if w['start_ns']<=t<=w['end_ns']]
        return dict(captures=len(indexes), published_cross_alignment=sum(bool(decisions[i][0]) for i in indexes),
                    published_shared_groups=sum(bool(decisions[i][1]) for i in indexes),
                    largest_active_edge_count=max((len(decisions[i][0]) for i in indexes),default=None))
    truth,scope,_=load_truth(sim,b,'tail')
    route=json.loads((sim/'route.json').read_bytes())
    rw=route['windows']
    if route['run_id']!=sim.name:raise ValueError('Different route recorded')
    def phase(t):
        for w in rw:
            if t<w['start_ns']:return 'drive_to/'+w['id']
            if t<=w['end_ns']:return 'dwell/'+w['id']
        return 'after_route'
    # Independent route-arrival XY is an extra coarse cross-check, not an
    # interpolated exact pose. Use only frames INSIDE stationary holds and
    # subtract both allowed deviations and per-rover mount offsets.
    old_active=[e for e in old.constraints.values() if e['kind']=='loop' and e['active']]
    known_all_false=(len(old_active)>0 and ref['loops']['accepted_evaluated']==len(old_active)
                     and ref['loops']['accepted_correct']==0)
    original_pairs={(e['source_frame'],e['target_frame']):e['T_targetcamera_sourcecamera'] for e in old_active}
    by_id={};activation={k:t for t,(active,_) in reversed(list(zip(stamps,decisions))) for k in active}
    for k,e in b.constraints.items():
        if e['kind']!='loop':continue
        faces=[b.keyframes[e[x]] for x in ('source_frame','target_frame')]
        ph=[phase(f['stamp_ns']) for f in faces]
        optical_range=float(np.linalg.norm(e['T_targetcamera_sourcecamera'][:3,3]))
        hold_bound=None
        if all(n.startswith('dwell/') for n in ph):
            arrival=[next(w for w in rw if w['id']==n.split('/')[1])['arrival_xy_yaw'][f['robot_id']][:2]
                     for n,f in zip(ph,faces)]
            # At the two dwell captures, position is within 0.17 m of the
            # route goal; the measured arrival itself was within 0.10 m.
            slack=2*(route['hold_guard_position_m']+route['position_tolerance_m'])
            for f in faces:slack+=np.linalg.norm(f['T_camera_base'][:3,3])
            hold_bound=max(0.,float(np.linalg.norm(np.subtract(*arrival)))-slack-optical_range)
        ids=e['source_frame'],e['target_frame']
        prior=original_pairs.get(ids)
        if prior is None and ids[::-1] in original_pairs:prior=np.linalg.inv(original_pairs[ids[::-1]])
        exact_false=bool(known_all_false and prior is not None and
                         np.allclose(prior,e['T_targetcamera_sourcecamera'],rtol=0.,atol=1e-8))
        by_id[k]=dict(state=e['state'],active=e['active'],reason=e.get('reason'),
            matches_previous_oracle_wrong_transform=exact_false,
            first_active_s=activation[k]/1e9 if k in activation else None,
            first_active_period=phase(activation[k]) if k in activation else None,
            endpoints=[dict(stamp_s=f['stamp_ns']/1e9,robot=f['robot_id'],period=n) for f,n in zip(faces,ph)],
            camera_range_m=optical_range,hold_lower_bound_error_m=hold_bound)
    active_before_meeting=[k for k,t in activation.items() if t<next(w for w in rw if w['kind']=='rendezvous')['start_ns']]
    active_final=[v for v in by_id.values() if v['active']]
    return dict(schema=1, flag=FLAG,enabled=enable,material_contradiction_veto=appearance_veto,encounter_strict_retry=strict_retry,
        material_checks=dict(Counter(checked.values())),retry_receipts=retry_receipts(b),
        candidate_reasons=dict(Counter(str(c.get('reason')) for c in b.candidates.values())),
        backend_receipt=code,recording=sim.name,config_sha256=sha(config),legacy_complete_checkpoint=before_terminal_flag,
        sensor_measurement_digest=h.hexdigest(),capture_order='per-source actual simulator time; ties by rover and ID',
        captures=len(frames),retained=len(b.keyframes),negative=at(negative),final_return=at(return_hold),
        terminal_truth_scope=scope,terminal_truth_frames=len(truth),terminal_return_poses=relative_errors(b,truth,return_hold),
        terminal_cross_constraint_states=dict(Counter(e['state'] for e in b.constraints.values() if e['kind']=='loop')),
        edge_audit=by_id,first_publication_s=min(activation.values())/1e9 if activation else None,
        before_true_meeting=dict(ever_active=len(active_before_meeting),
            matched_known_wrong=sum(by_id[k]['matches_previous_oracle_wrong_transform'] for k in active_before_meeting)),
        terminal_matches_known_wrong=sum(v['matches_previous_oracle_wrong_transform'] for v in active_final),
        considered_old_inputs_only=True,loaded_old_edges=False,forced_oracle_seed=False)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for n in ('recording','sim','config','out'):p.add_argument(n,type=Path)
    p.add_argument('--enable',action='store_true')
    p.add_argument('--material-veto',action='store_true')
    p.add_argument('--strict-retry',action='store_true')
    p.add_argument('--legacy-complete',action='store_true',help='For pre-terminal-flag checkpoints only: require completed route, exact graded inventory, no post-route frames')
    a=p.parse_args()
    if a.out.exists():p.error('Use a new report path, not an earlier result')
    result=run(a.recording,a.sim,a.config,a.enable,a.material_veto,a.legacy_complete,a.strict_retry)
    with a.out.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')

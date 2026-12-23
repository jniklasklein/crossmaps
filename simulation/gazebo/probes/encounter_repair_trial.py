"""Cold causal A/B for spatially separated, cross-rover camera constraints.

One flag in the backend differs. Inputs are the *same* completed native
frontend measurements from a complete two-source drive. Observe the actual
map's current base markers after both same-time camera inputs, including
non-keyframes. Only after prediction, grade both those online locations and
the terminal map's corrected location of those same historic observations.
No world frame, instance, room or future transform enters the estimator.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from preassign_shared import clip_order, grade, predict, save_capture
from collab_config import load_config
from collab_evaluation import error, rmse


FLAG = 'encounter_local_constraints'
ROBOTS = ('rover_a','rover_b')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def backend_receipt():
    import collab_backend
    app=Path(collab_backend.__file__).parent
    return {f:sha(app/f) for f in ('collab_backend.py','collab_config.py','collab_encounters.py','collab_material_evidence.py')
            if (app/f).is_file()}


def material_events(backend, checked):
    # The dashboard retains only the recent 300 candidate rows. Observe
    # unique pair IDs across the entire replay, not just its trailing page.
    for k,c in backend.candidates.items():
        decision=(c.get('verification') or {}).get('material_check')
        if decision:checked[k]=decision


def retry_receipts(b):
    rows={k:e['encounter_strict_retry'] for k,e in b.constraints.items() if 'encounter_strict_retry' in e}
    return dict(attempts=len(rows),outcomes=dict(Counter(v['status'] for v in rows.values())),
                total_ms=sum(v['elapsed_ms'] for v in rows.values()),edges=rows)


def anchor_pose(backend, anchor):
    if anchor is None: return None
    fid, relative = anchor
    f = backend.keyframes[fid]
    sm = backend.submaps[f['submap_id']]
    if not sm['aligned']: return None
    return sm['T_world_submap'] @ f['T_submap_camera'] @ relative


def relative(poses):
    if any(v is None for v in poses): return None
    return np.linalg.inv(poses[0]) @ poses[1]


def metrics(errors):
    known=[v for v in errors if v is not None]
    return dict(pairs=len(errors), estimated=len(known), unavailable=len(errors)-len(known),
                translation_rmse_m=rmse([x[0] for x in known]), rotation_rmse_deg=rmse([x[1] for x in known]),
                median_translation_m=float(np.median([x[0] for x in known])) if known else None,
                max_translation_m=max((x[0] for x in known),default=None),
                within_10cm_5deg=sum(t<=.1 and r<=5. for t,r in known),
                within_25cm_10deg=sum(t<=.25 and r<=10. for t,r in known),
                above_50cm=sum(t>.5 for t,r in known))


def period(t, windows):
    for w in windows:
        if t < w['start_ns']: return 'drive_to/'+w['id']
        if t <= w['end_ns']: return 'dwell/'+w['id']
    return 'after_route'


def export_measured_inputs(clip, evidence, out):
    """Rewrap already measured camera surfaces; never restore a map into a predictor."""
    m=json.loads((clip/'manifest.json').read_bytes())
    if m['mode']!='whole_maze_retained_keyframes' or evidence.parent.name!='benchmark-'+m['route_run_id']:
        raise ValueError('Unbound input recording')
    # Read each immutable NPZ directly. In particular do not reuse any pose
    # graph result, association decision or later corrected surface footprint.
    out.mkdir(exist_ok=False)
    for r,rows in m['robots'].items():
        for row in rows:
            p=evidence/('frame-'+row['source_frame_id']+'.npz')
            if sha(p)!=row['source_payload_sha256']:raise ValueError('Original source measurement changed')
            with np.load(p,allow_pickle=False) as d:
                f=json.loads(d['metadata'].item())
                if f['robot_id']!=r or f['seq']!=row['source_seq'] or f['stamp_ns']!=row['stamp_ns']:
                    raise ValueError('Source inventory mismatch')
                f.update({k:d[k] for k in ('T_local_camera','T_camera_base','K','rgb','depth','points_camera','colors','global_descriptor') if k in d})
                for i,s in enumerate(f['surfaces']):
                    for k in ('dino','clip','points_camera','capture_dino'):
                        field=f's{i}_{k}'
                        if field in d and d[field].size:s[k]=d[field]
                save_capture(out,f)


def run(clip, inputs, config, enable, appearance_veto=False, strict_retry=False):
    code=backend_receipt()
    manifest=json.loads((clip/'manifest.json').read_bytes())
    settings=load_config(config)
    if settings['backend'].get(FLAG) or settings['backend']['shadow_mode']:
        raise ValueError('Require original automatic, non-intervention source configuration')
    cfg={**settings['backend'], **({FLAG:True} if enable else {})}
    if appearance_veto:
        if settings['backend'].get('material_contradiction_veto'):raise ValueError('Material veto must be off in base config')
        cfg['material_contradiction_veto']=True
    if strict_retry:
        if not enable or settings['backend'].get('encounter_strict_retry'):raise ValueError('Strict retry needs encounter treatment only')
        cfg['encounter_strict_retry']=True
    schedule={r:[f['stamp_ns'] for f in manifest['robots'][r]] for r in ROBOTS}
    paired=bool(schedule[ROBOTS[0]]) and schedule[ROBOTS[0]]==schedule[ROBOTS[1]]
    if not paired and manifest.get('mode')!='whole_maze_retained_keyframes':
        raise ValueError('Native camera fixture requires identical paired camera stamps')
    snapshots=[]; changes=[]; active=(); checked={}
    def observe(b,h):
        nonlocal active
        material_events(b,checked)
        now=tuple(sorted(k for k,e in b.constraints.items() if e['kind']=='loop' and e['active']))
        if active!=now:
            changes.append(dict(stamp_ns=h['stamp'],old=list(active),new=list(now)))
            active=now
        if not paired or h['robot']!=ROBOTS[1]:return  # lexical order; both reports, same camera exposure.
        pair=[]
        for r in ROBOTS:
            source=b.sessions[b.robots[r]]
            trail=source.get('trail') or {}
            tip=trail.get('latest')
            pair.append((tip['anchor'],np.array(tip['relative'])) if tip and tip['frame']=='base' and
                        tip['stamp_ns']==h['stamp'] and not trail['tracking_lost'] else None)
        snapshots.append((h['stamp'],pair,relative([anchor_pose(b,a) for a in pair])))
    b,steps,heads,ms,cpu=predict(clip,{'robots':manifest['robots']},inputs,cfg,observe_ingest=observe)
    if (paired and len(snapshots)!=len(schedule[ROBOTS[0]])) or bool(b.config.get(FLAG))!=enable:
        raise ValueError('Incomplete paired observation manifest or wrong estimator flag')
    if bool(b.config.get('material_contradiction_veto'))!=appearance_veto:raise ValueError('Wrong material veto flag')
    if bool(b.config.get('encounter_strict_retry'))!=strict_retry:raise ValueError('Wrong retry flag')
    scored=grade(clip,manifest,inputs,b,steps,heads,ms,cpu)
    if not scored['whole_route']['scope']['primary_eligible']:
        raise ValueError('Diagnostic crop cannot substitute for the complete maze')
    # Prediction is over. Attach independent simulator labels/poses only now.
    gt_by_id={}; gt_by_stamp={}
    for h in heads:
        with np.load(clip/'evaluation'/h['rel'],allow_pickle=False) as oracle:
            opt=oracle['T_world_camera']
        gt_by_id[h['id']]=opt
        gt_by_stamp[h['robot'],h['stamp']]=opt@np.linalg.inv(manifest['T_base_camera'][h['robot']])
    groups={}; allrows=[]
    for t,anchors,online in snapshots:
        gt=relative([gt_by_stamp[r,t] for r in ROBOTS]); end=relative([anchor_pose(b,a) for a in anchors])
        errors=[error(T,gt) if T is not None else None for T in (online,end)]
        groups.setdefault(period(t,manifest['route_windows']),[]).append(errors)
        allrows.append(errors)
    def summarize(rows):
        return {k:metrics([r[i] for r in rows]) for i,k in enumerate(('online','terminal'))}
    edges={}; ever=set().union(*(s['new'] for s in changes))
    for key,e in b.constraints.items():
        if e['kind']!='loop':continue
        t,r=error(e['T_targetcamera_sourcecamera'],relative([gt_by_id[e['target_frame']],gt_by_id[e['source_frame']]]))
        edges[key]=dict(translation_m=t,rotation_deg=r,within_10cm_5deg=t<=.1 and r<=5,
                        active=bool(e['active']),state=e['state'],ever_active=key in ever)
    def edge_grade(name):
        subset={k:v for k,v in edges.items() if name=='all' or v[name]}
        return dict(total=len(subset),within=sum(v['within_10cm_5deg'] for v in subset.values()),
                    wrong=[k for k,v in subset.items() if not v['within_10cm_5deg']])
    h=hashlib.sha256()
    for _,_,p in clip_order(manifest):h.update(bytes.fromhex(sha(inputs/p)))
    whole=scored['whole_route']
    return dict(schema=1, flag=FLAG,enabled=enable,material_contradiction_veto=appearance_veto,encounter_strict_retry=strict_retry,
                material_checks=dict(Counter(checked.values())),retry_receipts=retry_receipts(b),
                candidate_reasons=dict(Counter(str(c.get('reason')) for c in b.candidates.values())),
                backend_receipt=code,manifest_sha256=sha(clip/'manifest.json'),config_sha256=sha(config),
                input_digest=h.hexdigest(),captures=scored['captures'],retained=scored['retained'],
                retained_ids=scored['retained_capture_ids'],retained_by_robot=scored['retained_by_robot'],
                effective_config_sha256=hashlib.sha256(json.dumps(b.config,sort_keys=True).encode()).hexdigest(),
                num_cross_proposals=len(edges),states=dict(Counter(v['state'] for v in edges.values())),
                closure_geometry={n:edge_grade(n) for n in ('all','active','ever_active')},
                edges=edges,alignment_transitions=changes,relative_base_pose=summarize(allrows),
                simultaneous_stamps=paired,retained_relative_camera_pairs=scored['estimated_cross_geometry'],
                relative_base_pose_by_period={k:summarize(rows) for k,rows in groups.items()},
                elapsed_sim_extent_s=(max(max(v) for v in schedule.values())-min(min(v) for v in schedule.values()))*1e-9,
                score=whole['global_objects'],camera=whole['causal_instance_views']['global_views'],
                online_conflicting_by_object={k:v['conflicting_published_support']
                    for k,v in whole['causal_instance_views']['by_object'].items() if v['conflicting_published_support']},
                shared_groups={k:v for k,v in whole['terminal_published_groups'].items() if k!='details'},
                end_by_zone=whole['by_object_zone'],causal_by_period=whole['causal_instance_views']['by_route_period'],
                shared_objects=sorted(k for k,v in whole['object_end_state'].items() if v=='shared'),
                ever_shared=scored['strict_on_retained']['ever_correct_shared'],
                losses_while_both_local=scored['strict_on_retained']['losses'],
                backend_ms=scored['backend_ingest_ms'],cpu_s=sum(cpu),evidence_bytes=scored['encoded_evidence_bytes_estimate'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('clip','inputs','config','out'): p.add_argument(name,type=Path)
    p.add_argument('--enable',action='store_true')
    p.add_argument('--material-veto',action='store_true',help='Explicit independent factor: broad material contradiction')
    p.add_argument('--strict-retry',action='store_true',help='Separate trial: bounded retry of wider-perspective measurements')
    p.add_argument('--from-archive',type=Path,help='Populate new INPUTS directory with original retained camera surfaces first')
    a=p.parse_args()
    if a.out.exists():p.error('Use a new report path, not an earlier result')
    if a.from_archive:export_measured_inputs(a.clip,a.from_archive,a.inputs)
    result=run(a.clip,a.inputs,a.config,a.enable,a.material_veto,a.strict_retry)
    with a.out.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')

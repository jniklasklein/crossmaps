"""Compact a set of paired preassign_shared.py results (no model/runtime inputs).

python summarize_preassign_shared.py --reference replay_control \
    replay_control=/tmp/shared-final-replay_control.json warp=/tmp/shared-final-warp.json
Prints JSON to stdout; leave raw inputs in scratch and version only the summary.
"""
import argparse
import hashlib
import json
from pathlib import Path

from preassign_shared import clip_order,compare_outputs


def compact(reports,reference='replay_control',times=None):
    ctrl=reports[reference]
    arms={}
    for arm,r in reports.items():
        delta=compare_outputs(ctrl,r)
        p=r['strict_on_retained']; q=r['strict_on_all_sensor_observations']; groups=r['final_roster_grade']
        ids={k:set(v['final_shared_ids']) for k,v in p['objects'].items()}
        refids={k:set(v['final_shared_ids']) for k,v in ctrl['strict_on_retained']['objects'].items()}
        arms[arm]=dict(retained=r['retained'],same_retained_captures_as_reference=delta['same_retained_captures'],
            clean_shared_distinct=sum(v['final_state']=='shared' for v in p['objects'].values()),strict=p['states'],
            all_sensor_strict=q['states'],all_sensor_shared_names=sorted(k for k,v in q['objects'].items() if v['final_state']=='shared'),
            named_object_states_vs_reference=delta['grade']['strict_on_retained']['changed'],
            gained=delta['grade']['strict_on_retained']['gained'],lost=delta['grade']['strict_on_retained']['lost'],
            pot_local_owners_by_rover={k:v['final_owners'] for k,v in p['objects'].items() if 'terracotta_' in k},
            common_ids={k:sorted(v) for k,v in ids.items() if v},
            reference_canonical_id_survives={k:bool(v&ids[k]) for k,v in refids.items() if v},
            pot_states={k:v['final_state'] for k,v in p['objects'].items() if 'terracotta_' in k},
            first_correct_shared_capture={k:v['first_shared'] for k,v in p['objects'].items() if 'first_shared' in v},
            first_correct_shared_elapsed_seconds={k:(times[v['first_shared']-1]-times[0])*1e-9 for k,v in p['objects'].items() if 'first_shared' in v} if times else None,
            middle_pot_members=r['correct_published_members'].get('tile_atrium/terracotta_1',{}),
            actual_effective_group_outcomes=groups['counts'],groups_witnessed_on_multiple_pots_at_least_twice=groups['groups_witnessed_on_multiple_pots_at_least_twice'],
            confirmed_cross_constraints=r['confirmed_cross_constraints'],relative_pose=r['estimated_cross_geometry'],
            estimated_evidence_bytes=r['encoded_evidence_bytes_estimate'],backend_service_ms=r['backend_ingest_ms'],
            backend_cpu_s=r['backend_ingest_cpu_seconds'],retention_policy=r['retention_policy'],
            mask_channel=r.get('mask_channel','native'))
    return dict(schema=1,cohort_name='two-rover maze atrium micro-route, 32 simultaneous pairs',
                manifests=dict(sensor_manifest_sha256=ctrl['clip_manifest_sha256'],config_sha256=ctrl['config_sha256']),
                scope=ctrl['scope'],reference=reference,reference_object_states={k:v['final_state'] for k,v in ctrl['strict_on_retained']['objects'].items()},
                order_of_local_owner_counts=['rover_a','rover_b'],sampled_frames=ctrl['captures'],
                limitations='Compared among identical frozen sensor inputs and pose-guarded local estimates on a single short static-object drive. All arms reconstruct geometry solely via ordinary automatic backend. CPU is process time in ingest, not accelerator inference or capture-to-dashboard latency. Ingest wall times collected while multiple cold backend-only processes ran; do not infer precise live slowdown. Missing/repeatedly unscored groups are not correct or wrong; small measured object parts are not dense whole-object contours. Supplemental time-cadence and channel-replacement arms are diagnostic only. See per-arm retention_policy / mask_channel.',arms=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sources',nargs='+')
    p.add_argument('--reference',default='replay_control')
    p.add_argument('--clip-manifest',type=Path,help='Exact sensor manifest for relative time to each correct shared identity')
    args=p.parse_args()
    files=dict(s.split('=',1) for s in args.sources)
    if len(files)!=len(args.sources):p.error('duplicate condition')
    data={name:Path(path).read_bytes() for name,path in files.items()}
    reports={name:json.loads(x) for name,x in data.items()}
    times=None
    if args.clip_manifest:
        raw=args.clip_manifest.read_bytes()
        if hashlib.sha256(raw).hexdigest()!=reports[args.reference]['clip_manifest_sha256']:p.error('Different clip manifest')
        times=[t for t,_,_ in clip_order(json.loads(raw))]
        if len(times)!=reports[args.reference]['captures']:p.error('Different capture count')
    result=compact(reports,args.reference,times)
    result['input_report_sha256']={name:hashlib.sha256(x).hexdigest() for name,x in data.items()}
    print(json.dumps(result,indent=2,allow_nan=False))

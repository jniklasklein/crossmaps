"""Publish comparable, compact A/B scorecards. Read completed predictions only."""
import argparse
import hashlib
import json
from pathlib import Path


def summary(files, cohort):
    reports={k:json.loads(p.read_bytes()) for k,p in files.items()}
    base=reports['stock']
    if base['enabled'] or base.get('material_contradiction_veto'):
        raise ValueError('Stock has a treatment enabled')
    is_twin=cohort in ('painted_twin','separate_room_transfer')
    keys=['flag','config_sha256','captures','retained']
    keys+=['recording','sensor_measurement_digest'] if is_twin else [
        'manifest_sha256','input_digest','retained_ids','retained_by_robot']
    for row in reports.values():
        if any(row[k]!=base[k] for k in keys):
            raise ValueError('Unequal exposure sequence, source, retention, or base policy')
        if not is_twin and (row['score']['jointly_visible']!=base['score']['jointly_visible'] or
              row['score']['bilateral_local']!=base['score']['bilateral_local'] or
              row['camera']['eligible_instance_views']!=base['camera']['eligible_instance_views']):
            raise ValueError('Comparison must hold independent opportunities and local owners fixed')
    def pick(d,fields):return {k:d[k] for k in fields if k in d}
    out={}
    for name,d in reports.items():
        v=out[name]=dict(receipt_sha256=hashlib.sha256(files[name].read_bytes()).hexdigest(),
            encounter_enabled=d['enabled'],material_veto_enabled=d.get('material_contradiction_veto',False),
            strict_retry_enabled=d.get('encounter_strict_retry',False),
            backend_receipt=d.get('backend_receipt'),material_checks=d.get('material_checks'),
            retry_summary=pick(d.get('retry_receipts',{}),('attempts','outcomes','total_ms')),
            retained_material_veto_rejections=(d.get('candidate_reasons') or {}).get('cross_view_material_conflict',0))
        if is_twin:
            v.update(pick(d,('negative','final_return','terminal_truth_scope','terminal_truth_frames',
                              'terminal_return_poses','terminal_cross_constraint_states')))
            edges=d.get('edge_audit',{})
            if edges:
                # The twin held negative ends before the first change of view;
                # also check the entire prefix until the actual first encounter.
                ever=[(k,x) for k,x in edges.items() if x['first_active_s'] is not None]
                before=[(k,x) for k,x in ever if x['first_active_period'] in {
                    'drive_to/twin_rooms','dwell/twin_rooms','drive_to/exit_rooms','dwell/exit_rooms',
                    'drive_to/approach_gallery','dwell/approach_gallery','drive_to/gallery_encounter'}]
                v.update(first_activation_sim_s=min((x['first_active_s'] for _,x in ever),default=None),
                    ever_accepted_before_first_meeting=len(before),
                    before_first_meeting_matches_original_wrong=sum(x['matches_previous_oracle_wrong_transform'] for _,x in before),
                    final_matches_original_wrong=sum(x['active'] and x['matches_previous_oracle_wrong_transform'] for x in edges.values()),
                    minimum_camera_range_early_false_m=min((x['camera_range_m'] for _,x in before if x['matches_previous_oracle_wrong_transform']),default=None),
                    max_stationary_pair_lower_bound_error_m=max((x['hold_lower_bound_error_m'] for _,x in before if x['hold_lower_bound_error_m'] is not None),default=None))
        else:
            v.update(pick(d,('score','camera','online_conflicting_by_object','shared_groups','shared_objects','ever_shared',
                'losses_while_both_local','states','closure_geometry','retained_relative_camera_pairs',
                'backend_ms','cpu_s','evidence_bytes')))
            v['alignment_changes']=[dict(stamp_ns=s['stamp_ns'],active=len(s['new'])) for s in d['alignment_transitions']
                                    if bool(s['old'])!=bool(s['new'])]
            v['zone_end']={k:x['clean_shared'] for k,x in d['end_by_zone'].items()}
            v['causal_by_phase']={k:pick(x,('eligible_instance_views','clean_shared','conflicting_published_support','unknown_published_support')) for k,x in d['causal_by_period'].items()}
            if d['relative_base_pose']['online']['pairs']:
                v['same_time_relative_base_pose']=d['relative_base_pose']
                v['same_time_relative_base_pose_by_phase']=d['relative_base_pose_by_period']
    return dict(schema=1,cohort=cohort,scope='Cold sensor-only prediction; fixed chronological input and separate post-hoc grading. One trajectory per cohort; do not pool across cohorts or call this live speed.',
        matched=pick(base,[k for k in keys if k!='retained_ids']),arms=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('cohort',choices=['systematic','archived_normal','painted_twin','separate_room_transfer'])
    p.add_argument('out',type=Path);p.add_argument('reports',nargs='+',help='stock=FILE, v1=FILE, etc.')
    a=p.parse_args()
    files=dict(x.split('=',1) for x in a.reports)
    if 'stock' not in files or len(files)!=len(a.reports) or len(files)<2:p.error('Need unique stock and treatment names')
    data=summary({k:Path(v) for k,v in files.items()},a.cohort)
    with a.out.open('x') as out:json.dump(data,out,indent=2,allow_nan=False);out.write('\n')

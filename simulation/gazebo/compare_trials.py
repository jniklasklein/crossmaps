#!/usr/bin/env python3
"""Read-only comparison of explicit saved benchmark runs; no ROS required."""
import argparse
from itertools import combinations
import json
import math
from pathlib import Path
import stat
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'crossmaps_dino_experimental'))
from collab_entity_report import attach_entity_score


def mapping(value):
    return value if isinstance(value, dict) else {}


def count(value):
    return value if type(value) is int and value >= 0 else None


def seconds(value):
    return value if type(value) in (float,int) and math.isfinite(value) and value >= 0 else None


def milestones(bucket):
    first = mapping(mapping(bucket).get('first_wall_s'))
    return {key:seconds(first.get(key)) for key in ('proposed','verified','correct_auto_accepted')}


def summarize(path):
    path = Path(path)
    if path.is_dir():
        path = path/'evidence'/'evaluation.json'
    row = dict(source=str(path),status='unreadable',warnings=[])
    try:
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size > 1024**2:
            raise ValueError('Expected regular evaluation.json of at most 1 MiB')
        with path.open('rb') as f:
            payload = f.read(1024**2+1)
        if len(payload)>1024**2:
            raise ValueError('Oversized evaluation.json')
        report = json.loads(payload)
        b = report['benchmark']; exp = b['experiment']
        if (report.get('schema') != 1 or b.get('schema') != 1 or not isinstance(exp,dict)
                or not b.get('run_id') or b['run_id'] != report.get('run_id')):
            raise ValueError('Not a version-1 simulation benchmark report for one run')
        windows = b['windows']
        if not isinstance(windows,list) or len(windows)>32:
            raise ValueError('Invalid window list')
        by_id = {w['id']:w for w in windows}
        plan = b.get('planned_phases') or windows
        if (not isinstance(plan,list) or len(plan)>32 or len(by_id)!=len(windows)
                or len({p['id'] for p in plan})!=len(plan) or not set(by_id).issubset(p['id'] for p in plan)):
            raise ValueError('Invalid phase plan')
        cov = mapping(report.get('coverage'))
        row.update(run_id=b['run_id'], scenario=b['scenario_id'], status=b['status'],
                   evaluation_status=report.get('status'), telemetry_complete=b.get('complete_telemetry') is True,
                   protocol_clean=b.get('protocol_clean') if type(b.get('protocol_clean')) is bool else None,
                   appearance=exp.get('appearance'), retrieval=exp.get('retrieval_mode'), seed=exp.get('noise_seed'),
                   local_pose=exp.get('local_pose','wheel'), alignment_mode=exp.get('alignment_mode','automatic'),
                   laser_slam_profile=exp.get('laser_slam_profile'), esam_detail_prompts=exp.get('esam_detail_prompts'),
                   perspective_checks=exp.get('perspective_checks',False), witness_search=exp.get('witness_search',False),
                   entity_view_diversity=exp.get('entity_view_diversity',False),
                   rendezvous_registration=exp.get('rendezvous_registration',False),
                   local_surface_boundaries=exp.get('local_surface_boundaries',False),
                   compact_reacquisition=exp.get('compact_reacquisition',False),
                   contrast_witnesses=exp.get('contrast_witnesses',False),
                   measured_part_recall=exp.get('measured_part_recall',False),
                   local_object_recovery=exp.get('local_object_recovery',False),
                   local_part_parents=exp.get('local_part_parents',False),
                   encounter_local_constraints=exp.get('encounter_local_constraints',False),
                   material_contradiction_veto=exp.get('material_contradiction_veto',False),
                   encounter_strict_retry=exp.get('encounter_strict_retry',False),
                   clip_exact_crop_acceleration=exp.get('clip_exact_crop_acceleration',False),
                   scene_identity_repairs=exp.get('scene_identity_repairs',False),
                   object_residual_guard=exp.get('object_residual_guard',False),
                   registered_held_view=exp.get('registered_held_view',False),
                   structural_floor=exp.get('structural_floor',False),compact_part_links=exp.get('compact_part_links',False),
                   structural_walls=exp.get('structural_walls',False),
                   record_camera_ownership=exp.get('record_camera_ownership',False),
                   object_rgbd_certificates=exp.get('object_rgbd_certificates',False),
                   rgbd_detail_regions=exp.get('rgbd_detail_regions',0),source_mask_tracks=exp.get('source_mask_tracks',False),
                   maze_route=exp.get('route_variant'), furnishings=exp.get('furnishings'),
                   protocol_hash=exp.get('protocol_hash'), code_hash=exp.get('code_hash'),
                   associated=count(cov.get('associated')), retained=count(cov.get('keyframes')), windows=[])
        all_counts = mapping(mapping(b.get('overall')).get('counts'))
        attach_entity_score(report, path.parent)
        row['entities'] = report.get('entity_accuracy')
        row['local'] = [dict(robot_id=r.get('robot_id'), samples=count(r.get('samples')),
                             position_rmse_m=seconds(r.get('position_rmse_m')), rotation_rmse_deg=seconds(r.get('rotation_rmse_deg')),
                             turn_yaw={k:dict(pairs=count(mapping(v).get('pairs')), rmse_deg=seconds(mapping(v).get('rmse_deg')))
                                       for k,v in mapping(r.get('turn_yaw')).items() if k in ('left','right')})
                        for r in report.get('local', []) if isinstance(r,dict)]
        row.update({k:count(all_counts.get(k)) for k in ('correct_auto_accepted','wrong_auto_accepted','unscored_auto_accepted')})
        for phase in plan:
            if phase['kind'] not in ('alias_negative','separate_start','rendezvous'):
                continue
            w = by_id.get(phase['id'],{})
            cnt = mapping(w.get('counts'))
            rev = w.get('revisit_prior_rendezvous')
            row['windows'].append(dict(id=phase['id'],kind=phase['kind'],status=w.get('status','not_reached'),
                    first_wall_s=milestones(w), retained_captures=mapping(w.get('retained_captures')),
                    wrong_auto_accepted=count(cnt.get('wrong_auto_accepted')),
                    unscored_auto_accepted=count(cnt.get('unscored_auto_accepted')),
                    revisit_first_wall_s=milestones(rev) if rev else None))
        flags = row['warnings']
        if row['status']!='completed':
            flags.append('Trial not completed: '+str(b.get('reason') or row['status']))
            if not b.get('planned_phases'):
                flags.append('Full plan unavailable; unreached windows are not listed')
        elif len(windows)!=len(plan) or any(w.get('status')!='closed' for w in windows):
            flags.append('Completed status conflicts with missing or unfinished phase windows')
        if not row['telemetry_complete']:
            flags.append('Incomplete event telemetry: timings and counts may be censored')
        if row['protocol_clean'] is not True:
            flags.append('Operator intervention invalidated the protocol' if row['protocol_clean'] is False else
                         'Protocol intervention check unavailable for this report')
        for w in row['windows']:
            if w['status']=='closed' and any(not count(w['retained_captures'].get(k)) for k in ('rover_a','rover_b')):
                flags.append('No retained capture from both rovers in '+w['id'])
        if row['unscored_auto_accepted'] != 0:
            flags.append('Some automatic constraints are unscored or scoring data is unavailable')
        if row['evaluation_status']!='ready' or row['retained'] is None or row['retained']==0 or row['associated']!=row['retained']:
            flags.append('Ground-truth association incomplete or unavailable')
        if not row['protocol_hash'] or not row['code_hash']:
            flags.append('Missing protocol or code identity')
    except (OSError,ValueError,TypeError,KeyError,AttributeError,RecursionError) as exc:
        row.update(status='unreadable', warnings=[f'No usable benchmark result: {exc}'])
    return row


def compare(paths):
    if not 1 <= len(paths) <= 64:
        raise ValueError('Supply 1–64 explicit recordings; no implicit scan')
    trials = [summarize(p) for p in paths]
    warnings = []
    for a,b in combinations((r for r in trials if r['status']!='unreadable'),2):
        reasons = []
        if a['run_id']==b['run_id']:
            reasons.append('duplicate trial, not independent')
        if (not a['protocol_hash'] or a['protocol_hash']!=b['protocol_hash'] or
                a['scenario']!=b['scenario'] or a['seed']!=b['seed']):
            reasons.append('different or unknown protocol (includes seed); not a paired comparison')
        if not a['code_hash'] or a['code_hash']!=b['code_hash']:
            reasons.append('different or unknown source revisions; isolate code changes before attributing a gain')
        factors = [k for k in ('appearance','retrieval','local_pose','alignment_mode','perspective_checks','witness_search','rendezvous_registration','local_surface_boundaries','structural_floor','compact_part_links','entity_view_diversity','object_rgbd_certificates','rgbd_detail_regions','source_mask_tracks','maze_route','furnishings','laser_slam_profile','esam_detail_prompts') if a.get(k)!=b.get(k)]
        if a.get('structural_walls')!=b.get('structural_walls'):factors.append('structural_walls')
        if a.get('record_camera_ownership')!=b.get('record_camera_ownership'):factors.append('record_camera_ownership')
        if a.get('compact_reacquisition')!=b.get('compact_reacquisition'):factors.append('compact_reacquisition')
        for key in ('contrast_witnesses','clip_exact_crop_acceleration','measured_part_recall','local_object_recovery','local_part_parents','encounter_local_constraints','material_contradiction_veto','encounter_strict_retry'):
            if a.get(key)!=b.get(key):factors.append(key)
        if a.get('scene_identity_repairs')!=b.get('scene_identity_repairs'):factors.append('scene_identity_repairs')
        if a.get('object_residual_guard')!=b.get('object_residual_guard'):factors.append('object_residual_guard')
        if a.get('registered_held_view')!=b.get('registered_held_view'):factors.append('registered_held_view')
        if len(factors)>1:
            reasons.append(', '.join(factors)+' vary; not a single-factor contrast')
        if reasons:
            warnings.append(dict(runs=[a['run_id'],b['run_id']],reasons=reasons))
    return dict(schema=1,trials=trials,pair_warnings=warnings,
                note='All requested trials shown. First-event time is wall seconds from arrival at the marked hold, using captures from both rovers in that hold. Missing timings are not zero. No success-only averages.')


def show(data):
    def val(v):
        return '—' if v is None else str(round(v,2)) if isinstance(v,float) else str(v)
    lines = [data['note']]
    for t in data['trials']:
        lines.append(f"\n{t.get('run_id',t['source'])}  [{t['status']}]")
        if t['status']!='unreadable':
            lines.append(f"  {t['scenario']}; {t['appearance']} / {t['retrieval']}; local pose {t['local_pose']}; alignment {t['alignment_mode']}; seed {t['seed']}; GT {val(t['associated'])}/{val(t['retained'])} retained keyframes; wrong/unscored automatic constraints {val(t['wrong_auto_accepted'])}/{val(t['unscored_auto_accepted'])}")
            if t['maze_route'] or t['perspective_checks'] or t['witness_search'] or t['entity_view_diversity']:
                lines.append(f"    route {t['maze_route'] or 'unspecified'}; perspective checks {t['perspective_checks']}; witness search {t['witness_search']}; entity view diversity {t['entity_view_diversity']}")
            for r in t['local']:
                turns = ', '.join(f"{side} {val(yaw['rmse_deg'])}° (n={val(yaw['pairs'])})" for side,yaw in r['turn_yaw'].items())
                lines.append(f"    {r['robot_id']} local RMSE {val(r['position_rmse_m'])} m / {val(r['rotation_rmse_deg'])}°; {val(r['samples'])} captures" + (f"; turn yaw RMSE: {turns}" if turns else ''))
            entities = t.get('entities') or {}
            if entities.get('status') == 'ready':
                shared = entities['collaborative']
                lines.append(f"    Entities: {shared['recovered_shared_visible_objects']}/{shared['shared_visible_objects']} jointly visible objects linked; {shared['wrong_links']} wrong, {shared['structure_only_links']} structure-only, {shared['unscored_links']} unscored.")
                actual=entities.get('physical_terminal')
                if actual:
                    families=', '.join(f"{k} {actual['counts'][k][0]}/{actual['counts'][k][1]}" for k in ('furnishing','wall','floor'))
                    lines.append(f"    Actual shared IDs at route end: {families}; {actual['excess_confirmed_ids']} excess IDs, {actual['mixed_endpoint_links']} mixed links.")
                for robot, local in entities['local'].items():
                    lines.append(f"      {robot}: {local['detected_object_views']} segmented / {local['entity_object_views']} with ID / {local['visible_object_views']} visible object-views")
            for w in t['windows']:
                times = ' / '.join(val(v) for v in w['first_wall_s'].values())
                lines.append(f"  {w['id']} [{w['kind']}, {w['status']}]: candidate / verified / correct automatic = {times} s; wrong/unscored = {val(w['wrong_auto_accepted'])}/{val(w['unscored_auto_accepted'])}")
                if w['revisit_first_wall_s']:
                    times = ' / '.join(val(v) for v in w['revisit_first_wall_s'].values())
                    lines.append(f"    vs earlier rendezvous: {times} s")
        lines.extend('  ! '+w for w in t['warnings'])
    for p in data['pair_warnings']:
        lines.append('! '+', '.join(p['runs'])+': '+'; '.join(p['reasons']))
    return '\n'.join(lines)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path,help='CrossMaps recording directory or evidence/evaluation.json')
    p.add_argument('--json',action='store_true',help='Print structured rows, nulls and comparability warnings')
    args = p.parse_args()
    if len(args.runs)>64:
        p.error('Supply at most 64 explicit recordings')
    data = compare(args.runs)
    print(json.dumps(data,indent=2,allow_nan=False) if args.json else show(data))
    return int(any(r['status']=='unreadable' for r in data['trials']))


if __name__ == '__main__':
    raise SystemExit(main())

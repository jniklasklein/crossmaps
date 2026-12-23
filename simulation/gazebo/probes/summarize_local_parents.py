"""Compact the blind replay's paired scores; keep near-stationary and spatial changes separate."""
import argparse
import hashlib
import json
from pathlib import Path


def compact(report):
    base=report['arms']['control']; out={'receipt':report['inputs_and_cost'],'arms':{}}
    for arm,a in report['arms'].items():
        metrics={
            'eligible_object_views':a['by_class']['all']['visible_frames'],
            'clean_owned_views':a['by_class']['all'].get('clean_owned',0),
            'one_to_one_iou_above_half_views':a['by_class']['all'].get('iou50',0),
            'whole_run_adjacent_view_switches':a['by_class']['all'].get('clean_switches',0),
            'transitions':a['transitions'],'switched_rover_objects':a['different_clean_id_changed_view_rover_objects'],
            'strict_repeatable_local_on_both':a['clean_lifetime_repeatable_bilateral'],
            'touching_furnishings':a['touching_furnishings'],
            'pot_pair_views':a['pot_pairs'].get('visible_pot_pairs',0),
            'pot_pair_views_separate_and_lifetime_pure':a['pot_pairs'].get('distinct_and_lifetime_pure',0),
            'pot_pair_views_both_dominant':a['neighbor'].get('both_dominant_pot_pairs',0),
            'pot_pair_views_same_dominant':a['neighbor'].get('same_dominant_pot_pairs',0),
            'pot_pair_views_both_clean_and_separate':a['neighbor'].get('clean_distinct_pairs',0),
            'owners_clean_on_multiple_objects_twice':a['owners_clean_on_multiple_objects_twice']}
        if arm!='control':
            metrics['mechanism']=a['mechanism']
            metrics['changed_view_differences']=a.get('changed_view_transitions_differing_from_control',[])
            metrics['neighbor_view_state_transitions']={k:v for k,v in a['neighbor_state_changes'].items()
                if len(set(k.split(' -> ')))>1}
            metrics['new_wrong_neighbor_joins']=[row for row in a['new_or_repaired_neighbor_joins']
                                                 if row['now']=='same_dominant_owner']
            metrics['clean_views_delta_by_object']={n:diff for n,c in a['named_views'].items()
                if (diff:=c.get('clean_owned',0)-base['named_views'][n].get('clean_owned',0)) != 0}
        out['arms'][arm]=metrics
    return out


def shared_receipt(scores, full, file_digest):
    inputs=scores['inputs_and_cost']['inputs']
    if (full['manifest_sha256']!=inputs['manifest_sha256'] or
        full['input_digest']!=inputs['shared_inputs']['ordered_content_sha256'] or
        full['captures']!=inputs['shared_inputs']['identical_npz']):
        raise ValueError('Not the same chronological full-drive source input')
    return dict(note='One cold run on the identical frozen backend input for every display arm; local '
                     'parent labels do not enter the estimator. This is not a measured increase in shared recall.',
                replay_report_sha256=file_digest, **{k:full[k] for k in (
                    'manifest_sha256','config_sha256','input_digest','backend_receipt','enabled',
                    'encounter_strict_retry','material_contradiction_veto','captures','retained',
                    'states','closure_geometry','score','camera','shared_objects','shared_groups')})


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('out',type=Path)
    p.add_argument('--clip',required=True,nargs=2,action='append',metavar=('NAME','SCORES_JSON'))
    p.add_argument('--shared-only',type=Path,help='For ONE scored clip, write a compact verified shared replay receipt instead')
    a=p.parse_args()
    if a.shared_only:
        if len(a.clip)!=1:p.error('Shared receipt requires exactly one scored clip')
        data=a.shared_only.read_bytes()
        result=shared_receipt(json.loads(Path(a.clip[0][1]).read_bytes()),json.loads(data),hashlib.sha256(data).hexdigest())
    else:
        result={name:compact(json.loads(Path(path).read_bytes())) for name,path in a.clip}
    with a.out.open('x') as out: json.dump(result,out,indent=2,sort_keys=True,allow_nan=False)


if __name__=='__main__':main()

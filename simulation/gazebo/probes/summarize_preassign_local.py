"""Re-grade the saved camera rasters and aggregate stage times; no models or simulation."""
import argparse
from pathlib import Path
import json

import numpy as np

from score_preassignment_dense import local, quantiles


def summary(root,clip):
    load=lambda name:json.loads((root/name).read_bytes())
    raw=load('record.json'); baseline=load('paired.json')
    marks=load('local-grade-final.json')
    result=dict(schema=1,frames=len(raw['frames']),frames_by_rover={r:sum(s['robot']==r for s in raw['frames'])
                for r in sorted({s['robot'] for s in raw['frames']})},clip='paired atrium micro-route',
        manifest_sha256=raw['manifest_sha256'],sensor_sha256=marks['sensor_sha256'],
        base_config_sha256=raw['config_sha256'],record_vs_cold_cached_projection_identical=marks['record_vs_cold_cached_control_equal'],
        scope='3 Hz, static objects. Independent fresh per-rover maps, fixed clock and masks; no ground truth used to propose or associate. Primary camera owners only; synthetic numeric IDs never compared between rovers.',
        definitions={'clean':'Positive dominant native owner with >=6 scored sites, >=20% of target and >=60% of claimed target pixels, and >=80% of all known pixels of that owner on this GT object. GT generic background included, void ignored.',
                     'distinct_lifetime':'Visible pair of pots with two distinct clean owners, each appearing cleanly on that target in >=2 captures and >=80% lifetime known pixel purity for that physical pot on this rover. Missing counts in denominator.',
                     'minority_pot_pixels':'Minority pot pixels under a projected ID with >=6 grid pixels on each of at least two visible pots. Not a count of confirmed shared edges.',
                     'time':'p50/p95 milliseconds. Native full service includes MPS synchronization; cached service replays fixed sensor neural outputs and recomputes map-dependent pooling. Full with treatment is estimated by adding each cached-arm delta to its paired native service. Not live or an end-to-end shared-backend time.',
                     'direct_stage':'Only time in the named methods; nested calls counted once. Footprint method includes compact witness tests and measured-row construction. Excludes call-site preparation and dense overlay composition, which are included in local service. All timings exclude recording export, shared matcher, transport and queues.',
                     'voxel_counts':'Actual end-of-clip counts, not RSS. Label cells are summed across the two rover-local maps.'},
        timing_native_full_ms=quantiles([f['control']['ms'] for f in raw['frames']]),arms={})
    for mode,name in [('paired','replay_control'),('paired','warp'),('birth','birth_only'),('birth','warp_birth'),
                      ('veto','warp_birth_veto'),('footprint','warp_footprint'),
                      ('fine','coarse_control'),('fine','fine_control'),('fine','fine_warp'),
                      ('repeatable','warp_repeatable_birth')]:
        r=local(clip,root/name); is_rep=mode=='repeatable'
        if is_rep:
            frames=load('warp_repeatable_birth/service.json')
            ix=[(f['robot'],f['stamp_ns']) for f in frames]
            cache=[f['cached_service_ms'] for f in frames]
            stages=[f['added_stages_ms'] for f in frames]
        else:
            frames=load(mode+'.json')['frames']
            ix=[(f['robot'],f['stamp_ns']) for f in frames]
            cache=[f[name]['ms'] for f in frames]
            stages=[f[name]['preassign_stage_ms'] for f in frames]
        if ix!=[(f['robot'],f['stamp_ns']) for f in raw['frames']]:
            raise ValueError(f'Unpaired report: {name}')
        ctrl=([f['coarse_control']['ms'] for f in frames] if mode=='fine' else
              [f['replay_control']['ms'] for f in baseline['frames']])
        delta=np.array(cache)-np.array(ctrl)
        ds=r['neighbor']; allobs=r['by_class']['all']
        stats=dict(total_clean_frames=allobs['clean_owned'],total_visible_frames=allobs['visible_frames'],
             adjacent_same_clean=allobs['same_clean'],adjacent_visible=allobs['adjacent_visible'],
             adjacent_switches=allobs['clean_switches'],both_clean=allobs['both_clean'],
             pots={n.split('/')[-1]:{k:v.get(k,0) for k in ('visible_frames','clean_owned','same_clean','clean_switches')}
                   for n,v in r['focus'].items() if 'terracotta_' in n},
             lifetime_pure_pot_pairs=r['lifetime_pure_pot_pairs'],
             lifetime_pure_bilateral_pots=[n for n in r['lifetime_pure_repeatable_on_both'] if 'terracotta_' in n],
             per_frame_clean_separate_pot_pairs=ds['clean_distinct_pairs'],
             simultaneously_dominant_pot_pairs=ds['both_dominant_pot_pairs'],same_dominant_pot_pairs=ds['same_dominant_pot_pairs'],
             minority_pot_pixels=ds['minority_pot_pixels_under_mixed_owner'],total_known_pot_pixels=ds['true_pot_pixels'],
             cached_service_ms=quantiles(cache),paired_delta_vs_15cm_ms=quantiles(delta),
             estimated_full_service_ms=quantiles(np.array([f['control']['ms'] for f in raw['frames']])+delta))
        if is_rep:
            stats['repeatable_proposal_added_stages_ms']=quantiles([sum(s.values()) for s in stages])
            stats['repeatable_proposal_stages_observed']=sorted(set().union(*(s.keys() for s in stages)))
        else:
            stats['direct_methods_observed']=sorted(set().union(*(s.keys() for s in stages)))
            stats['direct_methods_sum_ms']=quantiles([sum(s.values()) for s in stages])
        if mode=='fine':
            stats['final_voxel_memory']={f['robot']:f[name]['voxel_memory'] for f in frames}
        result['arms'][name]=stats
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('work',type=Path);p.add_argument('clip',type=Path)
    args=p.parse_args()
    print(json.dumps(summary(args.work,args.clip),allow_nan=False,indent=2))

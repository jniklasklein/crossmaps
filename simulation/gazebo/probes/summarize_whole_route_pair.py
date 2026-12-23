"""Export an audited, paired whole-maze comparison from paired_route_arms.py outputs."""
import argparse
import hashlib
import json
from pathlib import Path

from preassign_shared import compare_outputs


def read(path):
    payload=path.read_bytes()
    return json.loads(payload),hashlib.sha256(payload).hexdigest()


def local_summary(local):
    return dict(by_class=local['by_class'], lifetime_pure_repeatable_on_both=sorted(local['lifetime_pure_repeatable_on_both']),
                by_object_zone=local['by_object_zone'],all_object_views=local['all_object_views'],
                all_furnishing_image_neighbors=local['all_furnishing_image_neighbors'],
                neighbor=local['neighbor'], lifetime_pure_pot_pairs=local['lifetime_pure_pot_pairs'],
                measured_vs_projected_neighbor_mixing=local['measured_vs_projected_neighbor_mixing'])


def compare(control,treatment):
    """Reject differing visibility/exposure sets; changes use physical identities, not raw ID strings."""
    for k in ('scope','visibility_inventory'):
        if control[k]!=treatment[k]:raise ValueError(f'Cannot compare different route {k}')
    x,y=control['object_end_state'],treatment['object_end_state']
    if set(x)!=set(y):raise ValueError('Different jointly visible physical objects')
    gained=sorted(n for n,v in y.items() if v=='shared' and x[n]!='shared')
    lost=sorted(n for n,v in x.items() if v=='shared' and y[n]!='shared')
    a,b=(d['causal_instance_views'] for d in (control,treatment))
    for k in ('by_object','by_route_period'):
        if {n:v['eligible_instance_views'] for n,v in a[k].items()}!={n:v['eligible_instance_views'] for n,v in b[k].items()}:
            raise ValueError(f'Different exposure denominator: {k}')
    if control['macro_furnished_zones']['represented']!=treatment['macro_furnished_zones']['represented']:
        raise ValueError('Different represented furnishing zones')
    return dict(gained=gained,lost=lost,by_object_changes={n:[x[n],y[n]] for n in sorted(x) if x[n]!=y[n]},
                net_clean_distinct=len(gained)-len(lost),
                net_causal_clean_instance_views=b['global_views']['clean_shared']-a['global_views']['clean_shared'],
                net_judged_wrong_groups=treatment['terminal_published_groups']['wrong']-control['terminal_published_groups']['wrong'],
                net_unknown_groups=treatment['terminal_published_groups']['unknown']-control['terminal_published_groups']['unknown'])


def summarize(folder):
    from compare_maze_arms import compare as area_sensitivity
    observations={}; hashes={}
    for label in ('stock-shared','contrast-shared','stock-local','contrast-local','input-parity','generation'):
        observations[label],hashes[label]=read(folder/(label+'.json'))
    stock,contrast=(observations[name+'-shared'] for name in ('stock','contrast'))
    parity,generation=observations['input-parity'],observations['generation']
    if (generation['manifest_sha256']!=stock['clip_manifest_sha256'] or parity['captures']!=stock['captures']):
        raise ValueError('Native extraction does not match shared report')
    baseline=compare_outputs(stock,contrast)
    if not all(report['whole_route']['scope']['primary_eligible'] for report in (stock,contrast)):
        raise ValueError('This is not a primary-eligible full maze pair')
    change=compare(stock['whole_route'],contrast['whole_route'])
    arms={}
    for name in ('stock','contrast'):
        shared=observations[name+'-shared']; local=observations[name+'-local']
        s_reuse=bool(shared.get('exact_input_reuse')); l_reuse=bool(local.get('exact_input_reuse'))
        if (s_reuse and (parity['different_backend_inputs'] or shared['whole_route']!=stock['whole_route']) or
                l_reuse and (parity['different_local_rasters'] or local_summary(local)!=local_summary(observations['stock-local']))):
            raise ValueError('Claimed reuse is inconsistent with paired inputs or predictions')
        # Never present duplicated wall/CPU timing as an independent performance observation.
        arms[name]=dict(shared_result_reused=s_reuse, local_result_reused=l_reuse,
            shared_score='identical_to_stock' if s_reuse else shared['whole_route'],
            dense_local_score='identical_to_stock' if l_reuse else local_summary(local),
            ever_clean_shared=shared['strict_on_retained']['ever_correct_shared'],
            losses_of_clean_shared_while_both_local=shared['strict_on_retained']['losses'],
            first_clean_shared_capture={n:v['first_shared'] for n,v in shared['strict_on_retained']['objects'].items()
                                        if 'first_shared' in v},
            retained=shared['retained'], retained_by_robot=shared['retained_by_robot'],
            active_cross_constraints=shared['confirmed_cross_constraints'],
            cross_constraint_states=shared['cross_constraint_states'],estimated_relative_pose=shared['estimated_cross_geometry'],
            backend_ms=None if s_reuse else shared['backend_ingest_ms'],
            backend_cpu_s=None if s_reuse else shared['backend_ingest_cpu_seconds'])
    return dict(schema=1, experiment='cold_production_replay_stock_vs_frozen_contrast_witness',
                population=stock['whole_route']['scope']['sampling_mode'],captures=stock['captures'],
                clip_manifest_sha256=stock['clip_manifest_sha256'],config_sha256=stock['config_sha256'],
                input_report_sha256=hashes, input_parity=parity, contrast_witness_generation=generation,
                same_retained_captures=baseline['same_retained_captures'], changes=change,
                area_sensitivity=area_sensitivity(stock,contrast), arms=arms)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('paired_outputs',type=Path)
    p.add_argument('--output',type=Path,required=True)
    args=p.parse_args()
    result=summarize(args.paired_outputs)
    if '.runtime' in args.output.resolve().parts:p.error('Do not write experiment summaries into recording storage')
    with args.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')

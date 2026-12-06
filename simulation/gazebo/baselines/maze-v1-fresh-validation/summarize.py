"""Compare explicit, completed simulator runs without loading or changing any map.

Use the matching simulation runtime directory (experiment.json), not the
coordinator's replay directory. Optional --recordings handles archived controls.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

SIM = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SIM))
from compare_trials import compare


def load(path):
    return json.loads(path.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def select(row, names):
    return {k: row[k] for k in names}


def ratio(n, d):
    return round(n/d, 5) if d else None


def visible_furnishings(entity, expected_count, recovered):
    # Identity report's "local" uses named furnishings rather than coarse background.
    # Require agreement with the independent physical judge's cardinality and
    # the terminal graph's recovered names before using it as a shared cohort.
    by_rover = [set(n for n,o in r['objects'].items() if o['visible_views']>0)
                for r in entity.get('local',{}).values()]
    eligible = set.intersection(*by_rover) if len(by_rover)==2 else set()
    if len(eligible)!=expected_count or not set(recovered)<=eligible:
        return None
    return sorted(eligible)


def compare_furnishings(a, b):
    if any(r['terminal_whole_ids']['visible_furnishing_names'] is None for r in (a,b)):
        return None
    ga,gb=a['terminal_whole_ids'],b['terminal_whole_ids']
    common=set(ga['visible_furnishing_names'])&set(gb['visible_furnishing_names'])
    ra,rb=(set(g['confirmed_furnishings'])&common for g in (ga,gb))
    subsets = {'all':common,'book_spines':{n for n in common if n.startswith('reading_nook/book_')}}
    subsets['other_furnishings']=common-subsets['book_spines']
    return dict(
        eligible_in_both=sorted(common),gained=sorted(rb-ra),lost=sorted(ra-rb),retained=sorted(ra&rb),
        groups={k:dict(eligible=len(v),before=len(ra&v),after=len(rb&v)) for k,v in subsets.items()})


def single(run, recording):
    evdir = recording/'evidence'
    motion, whole, cutoff_path, truth_path = (evdir/'evaluation.json', run/'scene-graph-evaluation.json',
                                              run/'probe-estimator-cutoff.json', run/'probe-keyframe-truth.json')
    e, g, c, t = map(load, (motion, whole, cutoff_path, truth_path))
    manifest, route = load(run/'experiment.json'), load(run/'route.json')
    attested = sha(cutoff_path)
    if any(obj['run_id'] != run.name for obj in (e, e['benchmark'], g, c, t, manifest, route)):
        raise ValueError('Recording or evaluation belongs to a different run')
    if (t['estimator_cutoff_sha256'] != attested or g['cutoff_sha256'] != attested or
            set(c['frames']) != set(t['frames']) or g['retained_captures'] != len(c['frames'])):
        raise ValueError('The graph, emitted captures and independent optical truth must match the frozen cutoff')
    if (not e.get('terminal_sample') or e['status'] != 'ready' or route['status'] != 'completed' or
            e['coverage']['associated'] != len(t['frames']) or
            any(manifest.get(k)!=v for k,v in e['benchmark']['experiment'].items()) or
            not {'protocol_hash','code_hash','scene_geometry_hash'}<=e['benchmark']['experiment'].keys()):
        raise ValueError('Need a completed, consistent trial and terminal sample; do not use the later parked map')
    known, graph = g['actual_scene_shared_at_capture'], g['terminal_repaired_scene_graph']
    angles = select(e, ['local','shared','optimization','loops'])
    b = e['benchmark']
    local = g['local_at_capture']
    locals_ = {k: sum(r[k] for r in local.values()) for k in next(iter(local.values())) if isinstance(next(iter(local.values()))[k], int)}
    locals_.update(ownership_rate=ratio(locals_['named_owned_views'], locals_['visible_instance_views']),
                   adjacent_id_loss_rate=ratio(locals_['adjacent_disjoint_ids'], locals_['adjacent_owned_transitions']),
                   postgap_id_loss_rate=ratio(locals_['reacquired_disjoint_ids'],locals_['reacquired_transitions']))
    efile=evdir/'entity-evaluation.json'
    entity=load(efile) if efile.is_file() else {}
    if entity and (entity['run_id']!=run.name or entity['frames']!=g['retained_captures']):
        raise ValueError('Different physical entity evaluation cohort')
    physical=entity.get('physical_terminal',{})
    role=physical.get('by_role',{})
    furniture_opportunities=role.get('furnishing',{}).get('jointly_visible')
    if sum(r['jointly_visible'] for r in role.values())!=graph['jointly_visible_instances']:
        # Do not borrow a denominator from a second judge with different visible support.
        furniture_opportunities=None
    same_hold=[dict(id=w['id'],captures=w['retained_captures'],counts=select(w['counts'],
          ('proposed','verified','correct_auto_accepted','wrong_auto_accepted')),first_wall_s=select(w['first_wall_s'],
          ('proposed','verified','correct_auto_accepted')),proposal_receipt_latency_s=w['proposal_receipt_latency_s'])
          for w in b['windows'] if w['kind'] in ('rendezvous','separate_start')]
    timing={'by_hold':same_hold,'route_counts':b['overall']['counts'],'proposal_receipt_latency_s':b['overall']['proposal_receipt_latency_s'],
            'first_wall_from_start_s':select(b['overall']['first_wall_s'],('proposed','verified','correct_auto_accepted'))}
    sessions={s['robot_id']:s['session_id'] for s in c['sessions'].values()}
    revisit=g['atrium_revisit']
    return {
        'run':run.name, 'provenance':{'sessions':sessions,'protocol_clean':b['protocol_clean'],'complete_telemetry':b['complete_telemetry'],
            'captures':g['retained_captures'],'truth_associated':e['coverage']['associated'],'sha256':{
                'cutoff':attested,'optical_truth':sha(truth_path),'evaluation':sha(motion),'scene_graph':sha(whole),
                'entity_evaluation':sha(efile) if entity else None,'capture_order':g['capture_order_sha256'],
                'scene_graph_judge':g['judge_sha256'],'scene_graph_read_model':g['read_model_sha256']},
            'protocol_hash':manifest['protocol_hash'],'code_hash':manifest['code_hash'],'git_head':manifest['git_head'],
            'scene_geometry_hash':manifest['scene_geometry_hash'],'seed':manifest['noise_seed'],'route':manifest['route_variant'],
            'object_residual_guard':manifest.get('object_residual_guard',False)},
        'native_whole_ids_at_capture': {k:v for k,v in g['shared_at_capture'].items() if k not in ('incorrect_examples','incorrect_examples_truncated')}
            if g['shared_at_capture'] is not None else None,
        'whole_ids_at_capture': {k:v for k,v in known.items() if k!='incorrect_examples'} if known is not None else None,
        'whole_id_errors_at_capture':known['incorrect_examples'] if known is not None else None,
        'terminal_whole_ids':{**select(graph,('confirmed_distinct_instances','jointly_visible_instances','confirmed_furnishings',
                'shared_nodes_by_two_source_agreement','duplicate_shared_nodes','atrium_distinct_supported_ids','co_observed')),
            'distinct_instance_rate':ratio(graph['confirmed_distinct_instances'], graph['jointly_visible_instances']),
            'furnishings_jointly_visible':furniture_opportunities, 'repeat_supported_furnishing_rate':
                ratio(len(graph['confirmed_furnishings']),furniture_opportunities) if furniture_opportunities is not None else None,
            'visible_furnishing_names':visible_furnishings(entity,furniture_opportunities,graph['confirmed_furnishings'])},
        'less_strict_physical_link_judge':{k:physical[k] for k in ('by_role','furnishing_misses','camera_masks') if k in physical},
        'local_at_capture':local, 'local_across_rovers':locals_,
        'atrium_return':{'cohort':revisit['eligible_both'],'actual_whole_id_retention':revisit['shared_retention']['actual_scene_graph'],
            'fixture':{k:{'qualified_both':v['qualified_both'],'state':(v['shared_retention']['actual_scene_graph'] or {}).get('state'),
                'local_sources':{s:row.get('raw_local') for s,row in v['by_source'].items()}}
                for k,v in revisit['targets'].items()}},
        'pose':angles,'alignment_timing':timing,
    }, set(c['frames'])


def build(runs, recordings):
    if len(runs)!=len(recordings) or len(runs)!=len(set(runs)):
        raise ValueError('Expected distinct simulation runs and one matching recording for each')
    native=compare(recordings)
    collected=[single(p,r) for p,r in zip(runs,recordings)]
    rows=[r for r,_ in collected]
    sample_pairs=[]
    for i in range(len(rows)):
        for j in range(i+1,len(rows)):
            a,b=rows[i],rows[j]
            shared_sessions=set(a['provenance']['sessions'].values()) & set(b['provenance']['sessions'].values())
            common=len(collected[i][1]&collected[j][1])
            if shared_sessions or common:
                raise ValueError('Two nominally fresh drives unexpectedly share source sessions or capture IDs')
            sample_pairs.append({'runs':[a['run'],b['run']],'common_source_sessions':len(shared_sessions),'common_capture_ids':common,
                'common_visible_furnishings':compare_furnishings(a,b),
                'same_protocol':a['provenance']['protocol_hash']==b['provenance']['protocol_hash'],
                'same_judge':a['provenance']['sha256']['scene_graph_judge']==b['provenance']['sha256']['scene_graph_judge'],
                'same_graph_read_model':a['provenance']['sha256']['scene_graph_read_model']==b['provenance']['sha256']['scene_graph_read_model']})
    return {'schema':1,'scope':'independent drives, not a single-factor ablation; held room = subset of distinct capture pairs',
            'checks':sample_pairs,'pair_warnings':native['pair_warnings'],'trial_warnings':{r['run_id']:r['warnings'] for r in native['trials']},
            'runs':rows}


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runs',type=Path,nargs='+')
    ap.add_argument('--recordings',type=Path,nargs='+',help='Explicit coordinator recordings in the same order')
    ap.add_argument('--output',type=Path,help='Create a new JSON file; otherwise stdout')
    a=ap.parse_args()
    db=SIM.parents[1]/'crossmaps_dino_experimental/.runtime/collaboration'
    recordings=a.recordings or [db/('benchmark-'+r.name) for r in a.runs]
    out=json.dumps(build(a.runs,recordings),indent=2,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as f:f.write(out)
    else:print(out,end='')

"""Capture-prefix shadow selection with later return-frame scoring, not online replay."""
import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace

if __package__:
    from .rescore_graph import APP, Backend, assess, load_truth, relative_errors, select_edges
    from .score_separation import load_json
else:
    from rescore_graph import APP, Backend, assess, load_truth, relative_errors, select_edges
    from score_separation import load_json


def prefix_view(backend, stop_ns):
    """Strip future images, local poses, and any loop crossing the boundary."""
    frames={k:f for k,f in backend.keyframes.items() if f['stamp_ns'] < stop_ns}
    edges={k:e for k,e in backend.constraints.items() if e['kind']=='loop'
           and e['source_frame'] in frames and e['target_frame'] in frames}
    return SimpleNamespace(keyframes=frames,constraints=edges)


def measure(sim):
    if not re.fullmatch(r'[0-9]{8}-[0-9]{6}-[0-9]+',sim.name):
        raise ValueError('Expected timestamped simulator recording')
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+sim.name)/'evidence'
    report=load_json(folder/'evaluation.json',1024**2)
    b=report['benchmark']
    if (report['run_id']!=sim.name or b['run_id']!=sim.name or b['status']!='completed' or
            b['protocol_clean'] is not True or b['complete_telemetry'] is not True):
        raise ValueError('Requires a clean completed benchmark recording')
    periods=[w for w in b['windows'] if w['kind']=='rendezvous' and w['status']=='closed']
    if len(periods)!=2 or periods[0]['end_ns']>=periods[1]['start_ns']:
        raise ValueError('Expected two non-overlapping closed gallery dwells')
    backend=Backend.replay(folder)
    if backend.store_dir is not None or any(e['kind'] not in ('odometry','loop') for e in backend.constraints.values()):
        raise ValueError('Replay must be detached and free of external anchors')
    loops={k:e for k,e in backend.constraints.items() if e['kind']=='loop'}
    live=set(k for k,e in loops.items() if e.get('active'))
    verdicts={}; prefixes={}
    for name,cut in (('through_first_gallery',periods[0]['end_ns']+1),
                     ('strictly_before_return',periods[1]['start_ns'])):
        prefix=prefix_view(backend,cut)
        for k,e in prefix.constraints.items():
            if k not in verdicts:
                a,bf=(prefix.keyframes[e[x]] for x in ('source_frame','target_frame'))
                verdicts[k]=assess(a,bf,e['T_targetcamera_sourcecamera'])['verdict']
        eligible=[k for k in prefix.constraints if verdicts[k]=='no_veto']
        hypotheses=select_edges(prefix)
        guarded=select_edges(prefix,eligible_ids=eligible)
        prefixes[name]=dict(capture_cutoff_exclusive_ns=cut,
            retained_frames=len(prefix.keyframes),eligible_loops=len(prefix.constraints),
            withheld_loops=len(loops)-len(prefix.constraints),appearance_no_veto=len(eligible),
            arms=dict(recorded_active=dict(ids=sorted(live & prefix.constraints.keys()),reason='terminal_activity_of_prefix_edges'),
                      independent_consensus=hypotheses,appearance_and_consensus=guarded))
    # No simulator truth loaded until all prefix selection is final. Solver
    # now propagates only these selected loops using full-route local odometry.
    truth,scope,bounds=load_truth(sim,backend,'tail')
    computed={}
    for name,data in prefixes.items():
        for arm in data['arms'].values():
            chosen=frozenset(arm['ids'])
            if chosen not in computed:
                for k,e in loops.items(): e['active']=k in chosen
                backend._optimize()
                computed[chosen]=relative_errors(backend,truth,periods[1])
            m=computed[chosen]
            outcome=('abstained' if not chosen else 'no_truth_pairs' if not m['pairs'] else
                     'within_return_RMSE_tolerance' if m['translation_rmse_m']<=.1 and m['rotation_rmse_deg']<=5.
                     else 'outside_return_RMSE_tolerance')
            arm.pop('policy',None)
            arm.update(outcome=outcome,selected=len(chosen),final_return=m)
    return dict(run_id=sim.name,seed=b['experiment']['noise_seed'],profile=b['experiment']['sensor_profile'],
                stored_frames=len(backend.keyframes),loops=len(loops),truth_source=scope,
                retained_truth_frames=len(truth),truth_intervals_ns=bounds,return_start_ns=periods[1]['start_ns'],
                return_end_ns=periods[1]['end_ns'],prefixes=prefixes)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('simulation_run_directories',nargs='+',type=Path)
    args=p.parse_args()
    if len(args.simulation_run_directories)>8: p.error('Give at most eight explicit directories')
    result=[measure(sim) for sim in args.simulation_run_directories]
    print(json.dumps(dict(schema=1,runs=result,
        scope='Both loop endpoint captures and all local poses available to the selector strictly precede the indicated cutoff. '
              'Full-route local odometry only propagates the selected alignment; no held-out loop is active. Scoring is independent '
              'rolling-tail truth within the second gallery dwell, not full-route localization. Terminal retained loops can include '
              'verification or acceptance decisions made after the capture cutoff. This is not a decision-time replay. '
              'Zero selected = abstention, not a successful map; reported tolerance applies to return RMS (0.10 m and 5 degrees).'),
        indent=2,allow_nan=False))


if __name__=='__main__':
    main()

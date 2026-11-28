#!/usr/bin/env python3
"""Read-only lineage check for explicitly selected completed twin-room trials.

Run with the project's ROS/model Python (only the stored metadata is inspected).
The reference root is inspected one level deep; --reference-pattern limits the
comparison population. Output goes to stdout, never back into a recording.
"""
import argparse
from collections import Counter
from fnmatch import fnmatchcase
from itertools import combinations
import json
import math
from pathlib import Path
import re
import zipfile

if __package__:
    from .score_separation import load_json, member, plain_file
else:
    from score_separation import load_json, member, plain_file
from collab_backend import identifier


def require(condition, message):
    if not condition:
        raise ValueError(message)


def inventory(run):
    ev = run/'evidence'
    require(run.is_dir() and not run.is_symlink() and not ev.is_symlink(), 'Invalid recording directory')
    state = load_json(ev/'state.json', 32*1024**2)
    require(state['schema']=='crossmaps_collaborative_store_v1', 'Unsupported checkpoint')
    files = {p.stem[6:] for p in ev.glob('frame-*.npz')}
    sessions = state['sessions']
    require(len(files)<=16384 and len(sessions)<=512, 'Oversized checkpoint')
    indexed = {key for s in sessions.values() for key in s['keyframe_ids']}
    ids = dict(frames=files|indexed, sessions={s['session_id'] for s in sessions.values()},
               submaps=set(state['submaps']))
    return ids, files, indexed, state


def inspect(run, sim_root):
    ids, files, indexed, state = inventory(run)
    ev = run/'evidence'
    tag = run.name.removeprefix('benchmark-')
    require(bool(re.fullmatch(r'\d{8}-\d{6}-\d+',tag)) and run.name=='benchmark-'+tag, 'Invalid benchmark run name')
    sim = sim_root/tag
    require(not sim.is_symlink(), 'Invalid simulator directory')
    report = load_json(ev/'evaluation.json', 1024**2)
    control = load_json(run/'.crossmaps-run.json', 64*1024)
    route = load_json(sim/'route.json', 256*1024)
    truth = load_json(sim/'truth.json', 8*1024**2)
    exp = load_json(sim/'experiment.json', 256*1024)
    b = report['benchmark']
    require(control['run_id']==run.name and all(d['run_id']==tag for d in (exp,route,truth,report,b)),
            'Recording, score, truth or simulator run ID mismatch')
    require(b['status']==route['status']=='completed' and b['scenario_id']=='twin_rooms_v1', 'Expected completed twin-room trial')
    require(files==indexed, 'Orphan or missing frame archives')
    sessions, submaps = state['sessions'], state['submaps']
    require(set(state['robots'])=={'rover_a','rover_b'} and len(sessions)==2 and
            set(state['robots'].values())==set(sessions), 'Unexpected or inactive source sessions')
    require(state['reference_session'] in sessions and not state['pending_anchors'], 'Unexpected reference or pending anchors')
    require(set(submaps)=={k for s in sessions.values() for k in s['submap_ids']}, 'Unowned or missing submap')
    owners = {}
    rows, late, persisted_late = {}, [], []
    poll = report.get('updated_unix') if report.get('terminal_sample') is True else None
    if type(poll) not in (float,int) or not math.isfinite(poll):
        poll = None
    finish = route['windows'][-1]['end_ns']
    require(type(finish) is int and finish>0, 'Missing terminal route timestamp')
    for source,s in sessions.items():
        robot, sid = s['robot_id'],s['session_id']
        require(state['robots'][robot]==source==s['id']==identifier('source',robot,sid), 'Invalid session binding')
        members = {}
        for i,key in enumerate(s['submap_ids']):
            sub = submaps[key]
            require(sub['id']==key==identifier('submap',robot,sid,i) and sub['source_id']==source and
                    sub['session_id']==sid and sub['robot_id']==robot, 'Invalid submap ownership')
            for f in sub['keyframe_ids']:
                require(f not in members, 'Frame belongs to multiple submaps')
                members[f] = key
        require(set(members)==set(s['keyframe_ids']) and len(members)==len(s['keyframe_ids']), 'Inconsistent session keyframe index')
        for f in s['keyframe_ids']:
            require(re.fullmatch('[0-9a-f]{20}',f) and f not in owners, 'Invalid or duplicated frame ID')
            archive = ev/('frame-'+f+'.npz')
            plain_file(archive,32*1024**2)
            require(archive.stat().st_mtime>=control['created_unix']-1, 'Frame file predates the recording marker')
            with zipfile.ZipFile(archive) as z:
                m = member(z,'metadata',metadata=True)
            require(m['id']==f==identifier('keyframe',robot,sid,m['seq']) and m['robot_id']==robot and
                    m['source_id']==source and m['session_id']==sid and m['submap_id']==members[f],
                    'Frame metadata disagrees with checkpoint')
            owners[f] = (source, members[f])
            if m['stamp_ns']>finish:
                late.append(dict(robot=robot,sequence=m['seq'],stamp_ns=m['stamp_ns']))
            # Captured before the route cutoff can still be processed and
            # persisted after the evaluator's terminal poll. The benchmark
            # checkpoints via atomic replace, leaving the payload mtime intact.
            # Treat this as corroborating evidence only, never a unique ID
            # list reconstructed from mtimes (archived copies may alter them).
            if poll is not None and archive.stat().st_mtime > poll:
                persisted_late.append(dict(robot=robot,sequence=m['seq'],stamp_ns=m['stamp_ns'],
                    file_mtime_after_terminal_poll_s=round(archive.stat().st_mtime-poll,6)))
        rows[robot] = dict(session_id=sid, frames=len(s['keyframe_ids']), submaps=len(s['submap_ids']))
    for c in state['candidates'].values():
        for k in ('source','target'):
            require(c[k] in owners and owners[c[k]]==(state['robots'][c[k+'_robot']],c[k+'_submap']),
                    'Candidate endpoint belongs to another source or submap')
    kinds=Counter()
    for c in state['constraints'].values():
        kind = c['kind']; kinds[kind] += 1
        require(kind in ('odometry','loop') and c['source'] in submaps and c['target'] in submaps,
                'Unowned or unexpected constraint')
        if kind=='loop':
            for k in ('source','target'):
                require(owners.get(c[k+'_frame'])==(c[k+'_session'],c[k]), 'Loop endpoint belongs to another session or submap')
    cov = report['coverage']
    require(type(cov['keyframes']) is int and cov['keyframes']<=len(owners), 'Invalid frozen-report coverage')
    extra=len(owners)-cov['keyframes']
    # A frozen report can precede continued local mapping in an interactive
    # run. Timestamps alone cannot identify which frames were in the snapshot.
    consistency = ('same_count' if extra==0 else 'consistent_with_post_route_frames'
                   if report.get('terminal_sample') is True and extra==len(late) else 'unexplained_count_difference')
    more={}
    if consistency=='unexplained_count_difference' and extra and extra==len(persisted_late):
        # Per-rover local scores count only truth-associated rows. Require
        # full coverage and matching per-rover deficits before treating a
        # report/checkpoint difference as consistent with in-flight inputs.
        at_poll={r['robot_id']:r['samples'] for r in report.get('local',[])}
        after=Counter(f['robot'] for f in persisted_late)
        if cov['associated']==cov['keyframes'] and all(rows[r]['frames']-after[r]==at_poll.get(r) for r in rows):
            consistency='consistent_with_frames_persisted_after_frozen_sample'
            more=dict(terminal_poll_unix=poll,route_capture_cutoff_ns=finish,
                      post_poll_files=sorted(persisted_late,key=lambda f:f['stamp_ns']))
    return ids,dict(run=run.name, sessions=rows, constraints=dict(kinds), checkpoint_frames=len(owners),
                    scored_frames=cov['keyframes'], scored_with_truth=cov['associated'],
                    post_route_frames=sorted(late,key=lambda f:f['stamp_ns']), coverage_check=consistency, **more)


def audit(targets,sim_root,reference_root,pattern='*'):
    targets=list(map(Path,targets)); refs=Path(reference_root); sim_root=Path(sim_root)
    require(1<=len(targets)<=64 and len(set(p.name for p in targets))==len(targets),'Select 1–64 distinct trials')
    require(refs.is_dir() and sim_root.is_dir(), 'Reference and simulator roots must exist')
    paths={p.resolve() for p in targets}
    by_trial={}; trials=[]
    for run in targets:
        by_trial[run.name], row = inspect(run,sim_root)
        trials.append(row)
    reference_ids={k:set() for k in ('frames','sessions','submaps')}; names=[]; reference_issues=[]
    for run in sorted(refs.iterdir()):
        if (run.name.startswith('.') or not fnmatchcase(run.name,pattern) or run.resolve() in paths or
                not (run/'evidence').is_dir()):
            continue
        names.append(run.name)
        require(len(names)<=1024,'Reference directory contains too many recordings')
        try:
            ids,_,_,_ = inventory(run)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            reference_issues.append(dict(run=run.name,reason=str(exc)))
            continue
        for k in ids:
            reference_ids[k].update(ids[k])
    bridge={}
    for k,ref in reference_ids.items():
        sets=[d[k] for d in by_trial.values()]
        merged=set.union(*sets)
        bridge[k]=dict(target_unique=len(merged),reference_unique=len(ref),
                       between_trials_pairwise_collisions=sum(len(a&b) for a,b in combinations(sets,2)),
                       shared_with_references=len(merged&ref))
    ok=(bool(names) and not reference_issues and all(not v['between_trials_pairwise_collisions']
        and not v['shared_with_references'] for v in bridge.values()) and
        all(row['coverage_check']!='unexplained_count_difference' for row in trials))
    return dict(schema=1,ok=ok,reference_pattern=pattern,references=names,reference_issues=reference_issues,
                identity_overlap=bridge,trials=trials,
                note='Stored-ID audit, not proof of unique pixels. References checked by frame/index and session/submap IDs; '
                     'target NPZ metadata and candidate/loop ownership independently checked. Archived or deleted evidence outside '
                     'this reference set cannot be inspected. Frozen scorecards contain counts, not a list of frame IDs.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recordings',nargs='+',type=Path)
    p.add_argument('--sim-root',type=Path,required=True,help="simulator .runtime with per-run diagnostics")
    p.add_argument('--reference-root',type=Path,required=True,help="directory containing other CrossMaps recordings")
    p.add_argument('--reference-pattern',default='*',help="shell pattern applied only to reference directory names")
    args=p.parse_args()
    try:
        result=audit(args.recordings,args.sim_root,args.reference_root,args.reference_pattern)
    except (OSError,TypeError,ValueError,AttributeError,IndexError,KeyError,zipfile.BadZipFile) as exc:
        p.exit(2,f'Lineage audit unavailable: {exc}\n')
    print(json.dumps(result,indent=2,allow_nan=False))
    return int(not result['ok'])


if __name__=='__main__':
    raise SystemExit(main())

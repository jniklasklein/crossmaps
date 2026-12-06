"""Why wasn't a patch recovered until late? Trace the unchanged algorithm on causal prefixes.

The *post hoc* diagnostic selects the two endpoint handles of a terminal, independently
named atrium patch to inspect. No target label, selected ID, or terminal transform is
passed to any scheduling, matching, or replay decision.
"""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from replay_part_links import load_inputs
from replay_patch_return import GeometryBackend
import collab_surface_correspondence as matcher


def inspect(frames,poses,sessions,factors,excluded,targets,optical=None):
    scheduled=set(); audited=set(); hit={tuple(x):set() for x in targets}
    proposed=set(); direct={}; veto=set()
    schedule,contacts,claims=matcher._schedule,matcher._contacts,matcher._seed_claims
    def watch_schedule(*args):
        direct.update(args[2]);veto.update(args[3])
        out=schedule(*args)
        scheduled.update((a['id'],b['id']) for a,b in out)
        return out
    def watch_contacts(a,b,*args):
        pair=(a['id'],b['id']);audited.add(pair)
        out=contacts(a,b,*args)
        for h in out:
            key=tuple((f['robot_id'],f['session_id'],sid) for f,sid in zip((a,b),h['parts']))
            if key in hit:hit[key].add(pair)
        return out
    def watch_claims(frames,rows,bank):
        proposed.update(r['id'] for r in rows)
        return claims(frames,rows,bank)
    with ExitStack() as changes:
        for attr,fn in [('_schedule',watch_schedule),('_contacts',watch_contacts),('_seed_claims',watch_claims)]:
            changes.enter_context(patch.object(matcher,attr,fn))
        pred=matcher.surface_correspondences(frames,poses,sessions,factors=factors,excluded=excluded)
    kept={r['id'] for r in pred['relations']}
    evidence={}
    frames_by_id={f['id']:f for f in frames}
    for ends,h in targets.items():
        key=h['id']; selected=[tuple(v) for v in h['frames']]
        evidence[key] = dict(name=h['name'],pairs_with_passing_contacts=len(hit[ends]),
            two_witness_candidate=key in proposed,emitted=key in kept,terminal_witness_pairs=[
                dict(both_have_confirmed_poses=all(f in poses for f in pair),scheduled=pair in scheduled,
                     passed_image_check=pair in audited,passed_segment_contacts=pair in hit[ends]) for pair in selected])
        if optical is not None:
            for i,pair in enumerate(selected):
                if any(fid not in poses for fid in pair) or frozenset(pair) in veto:continue
                a,b=(frames_by_id[f] for f in pair)
                m=direct.get(pair,np.linalg.inv(poses[b['id']])@poses[a['id']])
                gt=np.linalg.inv(optical[b['id']])@optical[a['id']]
                delta=np.linalg.inv(gt)@m
                # Post-hoc only: did scheduling prevent a *currently viable* pair?
                f=evidence[key]['terminal_witness_pairs'][i]
                f.update(pose_source='direct_rgbd' if pair in direct else 'estimated_map',
                         diagnostic_image_check_if_tested=bool(matcher._camera_agrees(a,b,m)),
                         posthoc_pose_translation_error_m=float(np.linalg.norm(delta[:3,3])),
                         posthoc_pose_rotation_error_deg=float(np.degrees(np.arccos(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1)))))
    return evidence


def trace(folder,terminal,diagnose_pose=False):
    b,fs,_=load_inputs(folder)
    truth=json.loads((folder/'probe-keyframe-truth.json').read_bytes())
    grade=json.loads((folder/'scene-graph-evaluation.json').read_bytes())
    cutoff=json.loads((folder/'probe-estimator-cutoff.json').read_bytes())
    terminal_score,=[r for r in json.loads(terminal.read_bytes()) if r['run']==folder.name]
    if not terminal_score['cutoff']==truth['estimator_cutoff_sha256']==grade['cutoff_sha256']:raise ValueError('Wrong frozen terminal report')
    optical={k:np.array(f['T_world_camera']) for k,f in truth['frames'].items()} if diagnose_pose else None
    key=lambda x:(x['robot_id'],x['session_id'],x['segment_id'])
    targets={tuple(key(x) for x in h['endpoints']):dict(h,id=k) for k,h in terminal_score['atrium_details'].items()}
    watch={i for v in grade['atrium_revisit']['targets'].values() for w in v['by_source'].values() for leg in ('before','after') if (i:=w.get(leg))}
    ordered=list(cutoff['frames']);watch.add(ordered[-1]);by_id={f['id']:f for f in fs}
    if set(ordered)!=set(by_id):raise ValueError('Missing retained captures')
    engine=GeometryBackend(cutoff['config']);rows=[]
    for step,fid in enumerate(ordered,1):
        f=by_id[fid]
        fields=('robot_id','session_id','seq','stamp_ns','rgb_stamp_ns','received_monotonic','T_local_camera','T_camera_base','calibration_id',
                'feature_space_id','rgb','depth','K','global_descriptor','points_camera','colors','surfaces','part_mask_pairs','capture_dino_version','pose_quality')
        engine.ingest({k:f[k] for k in fields if k in f})
        if fid not in watch:continue
        ps={k:s['T_world_submap']@f['T_submap_camera'] for k,f in engine.keyframes.items() if (s:=engine.submaps[f['submap_id']])['aligned']}
        session={r:engine.sessions[k]['session_id'] for r,k in engine.robots.items()}
        details=inspect([by_id[k] for k in engine.keyframes],ps,session,engine.constraints.values(),engine.entity_exclusions,targets,optical)
        rows.append(dict(step=step,frame=fid,targets=details))
    ps={f['id']:s['T_world_submap']@f['T_submap_camera'] for f in fs if (s:=b.submaps[f['submap_id']])['aligned']}
    session={r:b.sessions[k]['session_id'] for r,k in b.robots.items()}
    return dict(run=folder.name,cutoff=terminal_score['cutoff'],scope='Post-hoc diagnosis of terminal atrium patch births; targets only instrument outputs, all predictions run without truth.',
                causal_reference_geometry=rows,
                actual_frozen_terminal_geometry=inspect(fs,ps,session,b.constraints.values(),b.entity_exclusions,targets,optical))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--terminal',type=Path,required=True);p.add_argument('--output',type=Path)
    p.add_argument('--diagnose-pose',action='store_true',help='Grade frozen pair poses and test existing image gate even on unscheduled witnesses (never fed to estimator)')
    a=p.parse_args();raw=json.dumps(trace(a.run.resolve(),a.terminal,a.diagnose_pose),indent=2,allow_nan=False)+'\n'
    if a.output:
        with a.output.open('x') as out:out.write(raw)
    else:print(raw,end='')

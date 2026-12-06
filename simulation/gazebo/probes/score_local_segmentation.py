"""Compare the actual shared-ID graph on the same retained RGB-D captures.

Replay source-local stages chronologically, without object labels, ground truth
poses or identity decisions. Rebuild the same corrected pose graph and relabel
the *changed* point samples with Gazebo only after the predictions are frozen.
This is not a new drive or dense-mask IoU. No source recording is written.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from replay_part_groups import graph
from replay_part_links import load_inputs
from score_entities import load_cohort, score_cohort
from score_recorded_shared_ids import summarize
from score_rendezvous_registration import camera_table, targets_and_duplicates, terminal_backend
from collab_part_appearance import capture_dino, retained_support
from collab_membership import retained_surfaces
from collab_shared_projection import projection_from_keyframe, render_shared_projection_with_ids


def replay_sources(frames, modes, *, compact_tracker=None):
    from collab_surface_boundaries import refine_surface_support
    if 'reacquisition' in modes:
        if 'compact' not in modes or compact_tracker is not None:raise ValueError('Choose compact + reacquisition without another tracker override')
        from collab_patch_reacquisition import ReacquiringCompactPartTracks
        compact_tracker=ReacquiringCompactPartTracks
    trackers={}; model=None; updated=[]
    for f in frames:
        original=f['surfaces']; surfaces=original; extras=[]
        if 'boundaries' in modes:
            surfaces,_=refine_surface_support(f['rgb'],f['depth'],f['K'],original)
        changed=[s for s,o in zip(surfaces,original) if s is not o and o.get('capture_dino') is not None]
        dense=None
        if changed or 'compact' in modes:
            if model is None:
                from part_cues import load_dense_dino
                model=load_dense_dino()
            dense=model.encode(cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB))
        if 'compact' in modes:
            from collab_compact_parts import CompactPartTracks
            key=(f['source_id'],'compact')
            if key not in trackers: trackers[key]=(compact_tracker or CompactPartTracks)()
            extra,_=trackers[key].observe(stamp_ns=f['stamp_ns'],bgr=f['rgb'],depth=f['depth'],
                K=f['K'],T_local_camera=f['T_local_camera'],dense=dense,existing_surfaces=surfaces)
            for row in extra:row.pop('capture_dino',None)
            extras.extend(extra)
        # Only repool *changed* measured pixels, and only if the recording
        # actually used a capture descriptor there. The compact arm must not
        # quietly upgrade appearance on all native objects of an older run.
        for s in changed:
            s.pop('capture_dino',None)
            desc=capture_dino(dense,retained_support(s['points_camera']),f['K'])
            if desc is not None:s['capture_dino']=desc
        surfaces=[*surfaces,*extras]
        if 'floor' in modes:
            from collab_floor_tracks import SourceFloorTracks
            key=(f['source_id'],'floor')
            if key not in trackers:trackers[key]=SourceFloorTracks()
            chain=(f.get('pose_quality') or {}).get('capture_chain') or {}
            extra,_=trackers[key].observe(stamp_ns=f['stamp_ns'],depth=f['depth'],K=f['K'],
                T_local_camera=f['T_local_camera'],T_camera_base=f.get('T_camera_base'),base_frame=chain.get('base_frame'))
            surfaces.extend(extra)
        native_ids={s['local_id'] for s in original}
        for s in surfaces:
            if s['local_id'] not in native_ids:
                if str(s.get('entity_id')).startswith('mask:part:'):
                    from collab_compact_parts import compact_support
                    s['points_camera']=compact_support(s['points_camera'])
                else:
                    s['points_camera']=retained_support(s['points_camera'])
        if len({s['local_id'] for s in surfaces})!=len(surfaces):
            raise ValueError('Replay reused a source-local surface ID')
        updated.append(dict(f,surfaces=retained_surfaces(surfaces)))
    return updated


def experiment(d,modes,witness):
    d=Path(d).resolve()
    b,frames,_=load_inputs(d)
    cfg=json.loads((d/'coordinator-config.json').read_bytes())
    if (cfg['perception'].get('local_surface_boundaries') or cfg['backend'].get('structural_floor') or
            cfg['backend'].get('compact_part_links') or any(str(s.get('entity_id')).startswith(('floor:','mask:part:'))
            for f in frames for s in f['surfaces'])):
        raise ValueError('Expected an untreated recording: cannot undo a past pre-fusion decision for the control')
    result={};panels=[];predictions={}
    for name,opts in [('baseline',set()),('treatment',modes)]:
        fs=replay_sources(frames,opts) if opts else frames
        arm=terminal_backend(b,fs,dict(b.config,object_rgbd_certificates=True,
                             rendezvous_registration=True,structural_floor='floor' in opts,compact_part_links='compact' in opts))
        arm._optimize();arm._update_entities()
        snap=graph(arm,d.name,name)
        rendered=[];pics=[]
        if witness:
            table=camera_table(arm)
            for fid in witness:
                f=arm.keyframes[fid]
                data,ids,truncated=render_shared_projection_with_ids(projection_from_keyframe(f,0.),table[f['robot_id']])
                rendered.append(dict(frame=fid,robot=f['robot_id'],visible_shared_ids=ids,truncated=truncated))
                im=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
                title=np.full((34,im.shape[1],3),24,np.uint8)
                cv2.putText(title,f"{name}   {f['robot_id']}",(10,25),cv2.FONT_HERSHEY_SIMPLEX,.68,(240,240,240),1,cv2.LINE_AA)
                pics.append(np.vstack((title,im)))
            panels.append(np.hstack(pics))
        predictions[name]=(fs,snap,dict(arm.inferred_memberships),rendered)
    # Judge only frozen outputs. Never use scored ownership for a mask or pose.
    for name,(fs,snap,ids,rendered) in predictions.items():
        cohort=load_cohort(d,physical_surfaces=True,include_point_votes=True,
            predicted_surfaces={f['id']:f['surfaces'] for f in fs})
        summary=summarize(cohort,snap,ids,True)
        collab=score_cohort(cohort,entity_ids=ids,identity_snapshot=snap)['collaborative']
        targets={s for s in collab['shared_visible_names']
                 if s.startswith(('architecture/floor/','tile_atrium/terracotta_','atrium_rubber_plant/'))}
        audit,_=targets_and_duplicates(collab,snap,summary,targets,cohort,ids)
        result[name]=dict(**summary,**audit,rendered=rendered,
                          surfaces=sum(len(f['surfaces']) for f in fs))
    report=dict(run=d.name,captures=len(frames),frame_hash=hashlib.sha256(
        '\n'.join(sorted(f['id'] for f in frames)).encode()).hexdigest(),features=sorted(modes),results=result)
    return report,np.vstack(panels) if panels else None


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--features',nargs='+',choices=['boundaries','floor','compact','reacquisition'],required=True)
    p.add_argument('--witness',nargs=2,metavar=('FRAME_A','FRAME_B'))
    p.add_argument('--output',type=Path);p.add_argument('--image',type=Path)
    a=p.parse_args()
    if a.image and not a.witness:p.error('--image requires --witness')
    for path in (a.output,a.image):
        if path and ('.runtime' in path.resolve().parts or path.exists()):p.error('Use new output paths outside recordings')
    report,panel=experiment(a.run,set(a.features),a.witness)
    if a.image:
        ok,data=cv2.imencode('.jpg',panel,[int(cv2.IMWRITE_JPEG_QUALITY),89])
        if not ok:raise ValueError('Could not encode witness')
        with a.image.open('xb') as f:f.write(data.tobytes())
    if a.output:
        with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    else:print(json.dumps(report,allow_nan=False,indent=2))

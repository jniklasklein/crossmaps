"""Replay measured source-floor ownership and report Gazebo pixel precision/coverage.

Offline terminal graph, not a live drive. Labels and capture truth are read by
the judge only after the estimated poses, sources and links are frozen.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json

import numpy as np
from replay_part_links import load_inputs
from score_rendezvous_registration import camera_table,terminal_backend
from collab_floor_tracks import SourceFloorTracks
from collab_shared_projection import _label_styles,projection_from_keyframe
from object_truth import ObjectTruth


def add_floor(arm):
    trackers=defaultdict(SourceFloorTracks);owners={}
    for f in sorted(arm.keyframes.values(),key=lambda f:(f['stamp_ns'],f['id'])):
        source=f['source_id']
        chain=f.get('pose_quality',{}).get('capture_chain') or {}
        ss,_=trackers[source].observe(depth=f['depth'],K=f['K'],T_local_camera=f['T_local_camera'],
                     stamp_ns=f['stamp_ns'],T_camera_base=f.get('T_camera_base'),base_frame=chain.get('base_frame'))
        if ss:owners[f['id']]=ss[0]['entity_id']
        # This arm re-runs the source tracker on *retained* frames. If a newer
        # recording already saved a live floor, never count that owner twice.
        f['surfaces']=[*(s for s in f['surfaces'] if not str(s.get('entity_id','')).startswith('floor:')),*ss]
    return owners


def experiment(d):
    from collab_floor_tracks import _floor_mask
    from score_entities import surface_votes
    d=Path(d)
    b,frames,_=load_inputs(d);arm=terminal_backend(b,frames,dict(b.config,rendezvous_registration=True,structural_floor=True))
    owners=add_floor(arm)
    arm._optimize();arm._update_entities();tables=camera_table(arm)
    groups={r:{e:g for e,g in m.items() if e.startswith('floor:')} for r,m in tables.items()}
    captures=defaultdict(Counter)
    for fid,e in owners.items():captures[arm.keyframes[fid]['robot_id']][e]+=1
    gt=json.loads((d/'probe-keyframe-truth.json').read_bytes())['frames']
    scene=ObjectTruth.from_sdf(d/'world'/'crossmaps_lab.sdf',physical_surfaces=True);target='architecture/floor/parquet'
    floor=next(i for i,n in scene.instances.items() if n==target);counts=defaultdict(Counter)
    by_gid=defaultdict(Counter);old_links=defaultdict(Counter);final=defaultdict(list)
    for fid,f in arm.keyframes.items():
        r=f['robot_id'];s=counts[r];eid=owners.get(fid)
        labels=scene.label(f['depth'],f['K'],np.asarray(gt[fid]['T_world_camera']),stride=4)
        for surf in f['surfaces']:
            if surf['entity_id'] is not None and not surf['entity_id'].startswith('floor:') and surf['entity_id'] in tables[r]:
                votes=surface_votes(surf['points_camera'],f['depth'],f['K'],labels,scene.instances,4)
                old_links[tables[r][surf['entity_id']]].update(votes)
        s['captures']+=1;s['known_floor_pixels']+=int(np.sum(labels==floor))
        gid=groups[r].get(eid)
        final[r].append((f['stamp_ns'],f['seq'],eid,gid))
        if eid is None:continue
        mask=_floor_mask(f['depth'],f['K'],f['T_camera_base'])[1][::4,::4]
        s['local_mask_captures']+=1
        def vote(prefix):
            s[prefix+'_correct']+=int(np.sum(mask&(labels==floor)))
            s[prefix+'_wrong']+=int(np.sum(mask&(labels>=0)&(labels!=floor)))
            s[prefix+'_void']+=int(np.sum(mask&(labels<0)))
        vote('local_floor')
        if gid:
            _,classes,_,styles=_label_styles(projection_from_keyframe(f,0.),tables[r])
            mask=np.asarray([bool(s and s[2]==gid) for s in styles])[classes][::4,::4]
            s['shared_mask_captures']+=1;vote('shared_floor')
            by_gid[gid][r]+=1
    # Fixed across runs: check the last two retained captures on each source,
    # including frames with no local floor owner at all.
    unlinked_near_end=[[r,seq,eid] for r,rows in sorted(final.items())
                       for _,seq,eid,gid in sorted(rows)[-2:] if not gid]
    return dict(run=d.name,target=target,sources={r:dict(c) for r,c in counts.items()},
                floor_members=groups,shared_captures_by_id=by_gid,source_track_captures=captures,unlinked_final=unlinked_near_end,
                other_links_with_floor_support={k:v.most_common(3) for k,v in old_links.items() if v[target]})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path,help='Create a new report outside the recording directory')
    args=p.parse_args()
    if args.output and ('.runtime' in args.output.resolve().parts or args.output.exists()):
        p.error('Choose a new report path outside recordings')
    report=json.dumps(experiment(args.run),indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as out:out.write(report)
    else:print(report,end='')

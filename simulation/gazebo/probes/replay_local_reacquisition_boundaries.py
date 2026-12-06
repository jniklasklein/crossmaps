"""Paired source-only continuation, not a simulator or downstream shared-match rerun.

Feed existing base masks, RGB, depth, camera calibration and local poses to
one fresh compact tracker per source, in retained capture order. Compare
the old whole-proposal output vs output clipped to the two measured track
witnesses. Neither treatment changes the trusted track or model input.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import cv2
import numpy as np

from replay_part_links import load_inputs
from part_cues import load_dense_dino
from score_entities import BACKGROUND, classify, surface_votes
from object_truth import ObjectTruth
from collab_patch_reacquisition import ReacquiringCompactPartTracks, _near_witness
from collab_compact_parts import CompactPartTracks
from collab_part_appearance import capture_dino


class WitnessClipped(ReacquiringCompactPartTracks):
    """Experimental negative control. Do NOT trim new surfaces in the live tracker."""
    def _output_patch(self,kw,flat,step,k,xyz,d):
        z=kw['depth'][::step,::step];K=kw['K'];pose=kw['T_local_camera']
        orig,last=self.tracks[k][:2]
        y,x=np.divmod(flat,z.shape[1]);depth=z[y,x]
        pts=np.column_stack(((x*step-K[0,2])*depth/K[0,0],(y*step-K[1,2])*depth/K[1,1],depth))
        local=np.ascontiguousarray(pts@pose[:3,:3].T+pose[:3,3],np.float32)
        keep=_near_witness(local,orig,last)
        if keep.all():return flat,xyz,d
        pts=pts[keep]
        if len(pts)<8:return None
        sel=np.linspace(0,len(pts)-1,min(128,len(pts)),dtype=int)
        clipped=np.ascontiguousarray(pts[sel],np.float32)
        measured=capture_dino(kw['dense'],clipped,K)
        if measured is None or min(float(measured@p.dino) for p in (orig,last))<.83:return None
        return flat[keep],clipped,measured


def evaluate(path):
    path=path.resolve();_,frames,_=load_inputs(path)
    model=load_dense_dino()
    trackers={}; outputs={}; anchors={};by_source_stamp={}
    for f in frames:
        key=(f['robot_id'],f['session_id'])
        if key not in trackers:trackers[key]=(ReacquiringCompactPartTracks(),WitnessClipped())
        old,new=trackers[key]
        native=[s for s in f['surfaces'] if not str(s.get('entity_id')).startswith(('mask:part:','wall:','floor:'))]
        dense=model.encode(cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB))
        kw=dict(stamp_ns=f['stamp_ns'],bgr=f['rgb'],depth=f['depth'],K=f['K'],
                T_local_camera=f['T_local_camera'],dense=dense,existing_surfaces=native)
        # The primary tracker observes each RGB-D image only once. The secondary
        # path cannot modify its tracks; both alternatives see identical state.
        original=CompactPartTracks.observe(old,**kw)
        new.tracks,new.last,new.pose=old.tracks,old.last,old.pose
        by_source_stamp[key,f['stamp_ns']]=f
        stages=[]
        for arm in (old,new):
            extra,masks=arm.reacquire(kw,original)
            # Keep just the route's sparse measurements and selected grid pixels.
            saved={}
            for s,(u,m) in zip(extra,masks):
                if u!=s['entity_id']:raise AssertionError('Output labels disagree')
                t=arm.tracks[int(u.split(':')[-1])]
                witnesses=[]
                for patch,stamp in ((t[0],t[3]),(t[1],t[2])):
                    reference=(by_source_stamp[key,stamp]['id'],u)
                    anchors[reference]=patch.xyz
                    witnesses.append(reference)
                saved[u]=(s['points_camera'],m[::4,::4],witnesses)
            stages.append(saved)
        outputs[f['id']]=stages
    # Prediction frozen above. Only now open independent simulator labels.
    truth=json.loads((path/'probe-keyframe-truth.json').read_bytes())['frames']
    scene=ObjectTruth.from_sdf(path/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    scores=[Counter(),Counter()];changes=Counter()
    frames_by_id={f['id']:f for f in frames};label_cache={}
    def optical_labels(f):
        if f['id'] not in label_cache:
            label_cache[f['id']]=scene.label(f['depth'],f['K'],np.asarray(truth[f['id']]['T_world_camera']),stride=4)
        return label_cache[f['id']]
    known={}
    for (fid,u),pts in anchors.items():
        f=frames_by_id[fid]
        votes=surface_votes(pts,f['depth'],f['K'],optical_labels(f),scene.instances,4)
        known[fid,u]=classify(votes,len(pts))[0]
    for f in frames:
        old,new=outputs[f['id']]
        if not old and not new:continue
        labels=optical_labels(f)
        changes['removed_regions']+=len(old.keys()-new.keys())
        changes['added_regions']+=len(new.keys()-old.keys())
        changes['retained_regions_with_different_mask']+=sum(not np.array_equal(old[k][1],new[k][1]) for k in old.keys()&new.keys())
        for s,observed in zip(scores,(old,new)):
            for u,(points,mask,witnesses) in observed.items():
                s['regions']+=1
                first,last=witnesses
                ref=known[first] if first!=last and known[first]==known[last] else None
                if ref is None:s['ungraded_owner']+=1;continue
                if ref==BACKGROUND:s['coarse_background_owner']+=1;continue
                votes=surface_votes(points,f['depth'],f['K'],labels,scene.instances,4)
                name,_=classify(votes,len(points))
                s['correct_named' if name==ref else 'ungraded_region' if name is None else 'wrong_named']+=1
                for key,count in zip(*np.unique(labels[mask],return_counts=True)):
                    label=scene.instances[int(key)] if key>0 else BACKGROUND if key==0 else None
                    s['correct_grid' if label==ref else 'unknown_grid' if label is None else 'wrong_grid']+=int(count)
    return dict(schema=1,run=path.name,captures=len(frames),
                scope='Same retained source inputs and model. Local compact reacquisition only; sparse GT-backed naming, 4px-grid overlay support versus independent labels of the actual first and last primary observations. Not a complete live mapper rerun.',
                change=dict(changes),whole_proposal=dict(scores[0]),measured_region=dict(scores[1]))


if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__);cli.add_argument('run',type=Path);cli.add_argument('--output',type=Path)
    a=cli.parse_args()
    if a.output and '.runtime' in a.output.resolve().parts:cli.error('Output must be outside recording storage')
    r=evaluate(a.run)
    if a.output:
        with a.output.open('x') as out:json.dump(r,out,indent=2,allow_nan=False);out.write('\n')
    print(json.dumps(r,indent=2))

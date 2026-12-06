"""Counterfactual: wrong inter-rover registration, identical local tracks.

Deliberately move every estimated B point and camera origin together AFTER
forming local tracklets. Never change images, their timestamps or truth.
No erroneous transform is written to the recording or returned to a mapper.
"""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import cv2
import numpy as np
from replay_dense_links import observations, tracks_from_frames, match_tracks
from replay_part_links import load_inputs


def run(sim_dir,cache,shifts):
    cv2.setNumThreads(1)
    backend,frames,_=load_inputs(sim_dir)
    obs=[]
    for f in frames:
        sub=backend.submaps[f['submap_id']]
        if not sub['aligned']:continue
        rel=f.get('T_submap_camera')
        if rel is None:rel=np.linalg.inv(sub['T_local_submap'])@f['T_local_camera']
        with np.load(cache/sim_dir.name/(f['id']+'.npz'),allow_pickle=False) as z:
            if str(z['frame_id'])!=f['id'] or int(z['stride'])!=4:raise ValueError('Mismatched cache')
            obs.append(observations(f,sub['T_world_submap']@rel,z['masks']))
    tracks=tracks_from_frames(obs)
    arms=[]
    for shift in shifts:
        delta=np.array([shift,0,0],dtype=np.float32)
        shifted=[[replace(p,xyz=p.xyz+delta,center=p.center+delta,low=p.low+delta,high=p.high+delta,
                          origin=p.origin+delta) if p.robot=='rover_b' else p for p in t] for t in tracks]
        arms.append((shift,match_tracks(shifted)))
    from score_dense_links import judge_cache,score_predictions
    ann,shared,_=judge_cache(cache,sim_dir);out=[]
    for shift,ps in arms:
        result=score_predictions([p for p in ps if p['state']=='confirmed'],ann,shared)
        out.append(dict(shift_x_m=shift,**{k:result[k] for k in ('predictions','unique_correct','outcomes')}))
    return dict(run=sim_dir.name,scope='existing local tracklets; deliberately shifted estimated rover B',
                arms=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--cache-root',type=Path,required=True)
    p.add_argument('--shifts',type=float,nargs='+',default=[0,.4,2.,20.])
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args();out=run(a.run,a.cache_root,a.shifts)
    a.output.write_text(json.dumps(out,indent=2)+'\n')
    print(out)

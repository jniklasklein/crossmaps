"""Replay wall/floor identities from the same estimated poses as instance replay.

Writes predicted masks to a scratch cache for *independent* evaluation by
score_dense_links.py --physical-surfaces. Never writes maps or annotations.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from replay_part_links import load_inputs
from collab_structural_surfaces import extract, link_patches


def replay(run, cache):
    backend, frames, _ = load_inputs(run)
    folder=cache/run.name
    folder.mkdir(parents=True,exist_ok=True)
    all_parts=[]
    for f in frames:
        s=backend.submaps[f['submap_id']]
        if s['aligned']:
            rel=f.get('T_submap_camera')
            if rel is None:rel=np.linalg.inv(s['T_local_submap'])@f['T_local_camera']
            patches,masks=extract(f['depth'],f['K'],s['T_world_submap']@rel,f['robot_id'],f['id'])
            all_parts.extend(patches)
        else:
            masks=np.empty((0,*f['depth'][::4,::4].shape),bool)
        np.savez_compressed(folder / (f['id']+'.npz'),masks=masks,frame_id=f['id'],stride=4)
    return dict(schema=1,run_id=run.name,patches=len(all_parts),predictions=link_patches(all_parts))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--cache-root',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args(); result=replay(args.run,args.cache_root)
    args.out.write_text(json.dumps(result,allow_nan=False)+'\n')
    print(result['run_id'],result['patches'],'local patches;',len(result['predictions']),'shared groups')

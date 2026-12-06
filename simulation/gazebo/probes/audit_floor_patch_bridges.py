"""Read-only: did measured earlier local floor footprints touch on a later view?

Use original capture-time LOCAL floor IDs to seed each source footprint, never
a cross-rover decision, Gazebo label, ground-truth pose, or offline relabel.
These are counterfactual measurements over the retained (not all live) frames.
No association is promoted. Explicitly exclude cells common to BOTH footprints
before reporting a measured bridge; also test four-neighbor continuity on the
current 7.5 cm grid to avoid jumping across a missing strip of floor.
"""
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import argparse,json

import cv2
import numpy as np

from replay_part_links import load_inputs
from collab_floor_tracks import _floor_mask


def contact(measured,history):
    both=measured & history
    return (len(both)>=max(5,.13*len(measured)) and
            np.linalg.eigvalsh(np.cov((np.asarray(sorted(both))*.15).T))[0]>=.065**2)


def connected_patches(xyz):
    ij=np.floor(xyz[:,:2]/.075).astype(int);lo=ij.min(0)
    im=np.zeros((ij.max(0)-lo+1),np.uint8);im[tuple((ij-lo).T)]=1
    n,labels=cv2.connectedComponents(im,connectivity=4)
    return [{tuple(row) for row in (np.argwhere(labels==k)+lo)//2}
            for k in range(1,n) if np.sum(labels==k)>=16]


def experiment(d):
    b,fs,_=load_inputs(d)
    groups=defaultdict(list)
    for f in fs:groups[f['robot_id'],f['session_id']].append(f)
    output={}
    for source,frames in groups.items():
        rows=[]
        for f in sorted(frames,key=lambda f:f['stamp_ns']):
            owner=next((s['entity_id'] for s in f['surfaces'] if str(s['entity_id']).startswith('floor:')),None)
            base=((f.get('pose_quality') or {}).get('capture_chain') or {}).get('base_frame','')
            if (f.get('T_camera_base') is None or base.split('/')[-1]!='base_footprint'
                    or (f['T_local_camera']@f['T_camera_base'])[2,2]<.98):continue
            m=_floor_mask(f['depth'],f['K'],f['T_camera_base'])
            if m is None:continue
            T=f['T_local_camera'];xyz=m[2]@T[:3,:3].T+T[:3,3]
            cells={tuple(v) for v in np.floor(xyz[:,:2]/.15).astype(int)}
            z=float(np.median(xyz[:,2]))
            if len(cells)<12:continue
            rows.append((f,owner,z,cells,connected_patches(xyz)))
        history=defaultdict(set); heights={}; bridges=defaultdict(list)
        for f,owner,z,cells,patches in rows:
            for a,c in combinations(sorted(history),2):
                if max(abs(z-heights[a]),abs(z-heights[c]))>.045:continue
                if not(contact(cells,history[a]) and contact(cells,history[c])):continue
                exclusive=(history[a]-history[c],history[c]-history[a])
                strict=any(all(contact(component,h) for h in exclusive) for component in patches)
                bridges[a,c].append((f,owner,strict))
            if owner is not None:
                if len(history[owner]|cells)<=6000:history[owner].update(cells)
                heights.setdefault(owner,z)
        records=[]
        for (a,c),witnesses in sorted(bridges.items()):
            strict=[f for f,_owner,ok in witnesses if ok]
            independent=sum(bool(b._distinct_views(f,g)) for f,g in combinations(strict,2))
            records.append(dict(owners=[a,c],raw_contacts=len(witnesses),unassigned=sum(
                owner is None for _f,owner,_ok in witnesses),strict_distinct_view_pairs=independent,
                strict_seq=[f['seq'] for f in strict]))
        output[source[0]]=records
    return dict(run=Path(d).name,captures=len(fs),policy='Measured single connected component against two exclusive earlier source footprints; descriptive only.',sources=output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    print(json.dumps(experiment(p.parse_args().run),indent=2))

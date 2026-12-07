"""After-the-fact local segment→entity audit for the dense preassignment A/B.

Scores *all* visible named instances independently of appearance or a requested
object list. A row is a depth-tested current numeric segment, never an overlay.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from warp_measured_owners import _support


def grade(pixels):
    labels,counts=np.unique(pixels,return_counts=True)
    if not len(labels):return None
    j=int(counts.argmax())
    return int(labels[j]) if labels[j]>0 and counts[j]>=6 and counts[j]>=.8*len(pixels) else None


def audit(clip, arm, allow_partial=False):
    m=json.loads((clip/'manifest.json').read_bytes()); names={int(k):v for k,v in m['evaluation']['instances'].items()}
    if m['evaluation']['stride']!=4:raise ValueError('Unsupported grid stride')
    stats=defaultdict(Counter); robust_history=defaultdict(Counter); observed=Counter()
    for r,rows in m['robots'].items():
        prev={}
        for item in rows:
            path=item['path']; target=arm/'shared_inputs'/path
            if not (arm/'rasters'/path).exists():
                if allow_partial:break
                raise ValueError(f'Missing current raster: {path}')
            with np.load(clip/path,allow_pickle=False) as inp:
                z=inp['depth'][::4,::4];K=inp['K'].astype(float);K[:2]/=4
            with np.load(clip/'evaluation'/path,allow_pickle=False) as g:gt=g['labels'].reshape(-1)
            with np.load(arm/'rasters'/path,allow_pickle=False) as a:
                vox=dict(zip(a['seg_ids'].tolist(),a['seg_vox'].tolist())) if 'seg_vox' in a else {}
            clean=defaultdict(dict);any_hit=set()
            with np.load(target,allow_pickle=False) as a:
                f=json.loads(a['metadata'].item())
                if f['stamp_ns']!=item['stamp_ns'] or f['robot_id']!=r:raise ValueError('Mismatched source')
                for i,row in enumerate(f['surfaces']):
                    sid=str(row['local_id'])
                    if not sid.isdecimal(): continue
                    xyz=a[f's{i}_points_camera']
                    sites=_support({'points_camera':xyz},K,z)
                    pix=gt[sites]
                    any_hit.update(int(n) for n in np.unique(pix[pix>0]))
                    tid=grade(pix)
                    if tid is not None:clean[tid][sid]=(vox.get(sid),row['entity_id'])
            visible,cnt=np.unique(gt[gt>0],return_counts=True)
            observed[r]+=1
            for tid in visible[cnt>=12]:
                s=stats[names[int(tid)]];s['visible']+=1
                cur=clean[tid]
                s['any_numeric_measured_site']+=tid in any_hit
                s['has_pure_segment']+=bool(cur)
                s['has_pure_owned_segment']+=any(e is not None for _,e in cur.values())
                if cur and all(e is None for _,e in cur.values()):
                    s['only_pure_unowned']+=1
                    if any(n is None for n,e in cur.values()):s['unowned_voxel_count_unavailable']+=1
                    elif all(n<8 for n,e in cur.values()):s['all_unowned_below_8_vox']+=1
                    else:s['some_unowned_at_least_8_vox']+=1
                if tid in prev:
                    s['adjacent_visible']+=1
                    s['prior_and_current_share_pure_sid']+=bool(set(cur)&prev[tid])
                for sid in cur:robust_history[r,names[int(tid)]][sid]+=1
            prev={tid:set(clean[tid]) for tid in visible[cnt>=12]}
    counts={r:{n:dict(c) for (robot,n),c in robust_history.items() if robot==r} for r in observed}
    return dict(captures=dict(observed),frame_counts=dict(stats),pure_segment_view_counts=counts,
                scope='Pure numeric segment >=6 GT sites and >=80% of all its distinct depth-consistent current grid sites, including unknown/background. Voxel size test uses accumulated native unfiltered support (<8 is definitely below eligibility; >=8 does not prove eligibility). No GT used upstream.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip',type=Path);p.add_argument('arm',type=Path)
    p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    if '.runtime' in args.out.resolve().parts: p.error('Choose a new report outside managed storage')
    result=audit(args.clip,args.arm)
    with args.out.open('x') as out:json.dump(result,out,indent=2,sort_keys=True,allow_nan=False)

"""Separate current measured SID/EID contamination from camera-only ownership.

Non-causal diagnostic; runs after both arms. Enumerates every material two-pot
camera mix and tests its *same* local entity ID on source measurement sites.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np
from warp_measured_owners import _support


def audit(clip, arm):
    m=json.loads((clip/'manifest.json').read_bytes())
    names={int(k):v for k,v in m['evaluation']['instances'].items()}
    pots=[k for k,v in names.items() if v.startswith('tile_atrium/terracotta_')]
    bad=[];t=Counter()
    for r,entries in m['robots'].items():
        for row in entries:
            path=row['path'];stamp=row['stamp_ns']
            with np.load(clip/'evaluation'/path,allow_pickle=False) as g:gt=g['labels'].reshape(-1)
            with np.load(clip/path,allow_pickle=False) as inp:
                z=inp['depth'][::4,::4];K=inp['K'].copy();K[:2]/=4
            with np.load(arm/'rasters'/path,allow_pickle=False) as a:
                camera=a['owners'].ravel(); lut=a['local_ids'].tolist()
                ix=a['measured_ix']; local=a['measured_ids'].astype(int)-1
            with np.load(arm/'shared_inputs'/path,allow_pickle=False) as a:
                f=json.loads(a['metadata'].item()); by_e={}
                for i,s in enumerate(f['surfaces']):
                    if s['entity_id'] is None:continue
                    if not str(s['local_id']).isdecimal() and not str(s['entity_id']).startswith('mask:warp:'):continue
                    si=_support({'points_camera':a[f's{i}_points_camera']},K,z)
                    by_e.setdefault(str(s['entity_id']),[]).append((s['local_id'],si))
            measurements={str(eid):ix[local==eid] for eid in np.unique(local[local>=0])}
            for eid,groups in by_e.items():
                if eid.startswith('mask:warp:'):
                    measurements[eid]=np.unique(np.concatenate([arr for _,arr in groups]))
            for v in measurements.values():
                phys=gt[v];ct=[int(np.count_nonzero(phys==p)) for p in pots]
                if sum(n>=3 for n in ct)>=2:
                    t['measured_mixed_owner_frames_at_3_sites_each']+=1
                    t['measured_minority_pot_sites_at_3']+=sum(ct)-max(ct)
                if sum(n>=6 for n in ct)>=2:
                    t['measured_mixed_owner_frames_at_6_sites_each']+=1
                    t['measured_minority_pot_sites_at_6']+=sum(ct)-max(ct)
            for slot in np.unique(camera):
                if slot<=0:continue
                pix=gt[camera==slot];ct=[int(np.count_nonzero(pix==p)) for p in pots]
                if sum(n>=6 for n in ct)<2:continue
                eid=str(lut[slot-1]) if lut else str(int(slot))
                v=measurements.get(eid,np.empty(0,np.int64))
                cur=gt[v];meas=[int(np.count_nonzero(cur==p)) for p in pots]
                sid_rows={sid:[int(np.count_nonzero(gt[six]==p)) for p in pots] for sid,six in by_e.get(eid,[])}
                minority=sum(ct)-max(ct)
                if sum(n>=3 for n in meas)<2:
                    kind='camera_mix_no_second_measured_pot_at_3_sites'
                elif any(sum(n>=3 for n in zz)>=2 for zz in sid_rows.values()):
                    kind='mixed_within_a_measured_segment'
                else:
                    kind='one_entity_multiple_measured_segments'
                t[kind]+=1;t[kind+'_minority_pixels']+=minority
                bad.append(dict(robot=r,ns=stamp,entity=eid,kind=kind,camera_pot_sites=ct,measured_pot_sites=meas,
                                source_sid_pot_sites=sid_rows))
    return dict(name='three_terracotta_neighbors',pot_order=[names[k] for k in pots],stats=t,cases=bad,
        scope='Material camera mix >=6 pixels on each of 2 GT pots. Source EID evaluates native numeric measured sites (ambiguous overlapping samples removed), plus true current mask:warp footprint points when present. SID breakdown includes shared samples. Later safety threshold 3 sites is reported separately from 6. Near-zero observed sites are not proof that the rest of the entity is correct.')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip',type=Path);p.add_argument('arm',type=Path)
    p.add_argument('--out',required=True,type=Path);args=p.parse_args()
    result=audit(args.clip,args.arm)
    with args.out.open('x') as out:json.dump(result,out,indent=2,sort_keys=True,allow_nan=False)

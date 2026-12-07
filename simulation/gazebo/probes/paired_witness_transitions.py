"""Post-prediction paired local-ID transition audit. For each visible named
object in two consecutive captures by the *same* rover, compare clean owners
in the two cold arms. An unowned, mixed or weakly covered view counts as missing.
No alignment or equivalence of local numeric IDs across rovers is assumed.
"""
import argparse,json
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
from compare_warp_camera_ids import assess,decode


def clean(path,gt,table):
    if path.exists():
        with np.load(path,allow_pickle=False) as data:
            if int(data['stamp_ns'])!=int(path.stem):raise ValueError('Wrong prediction timestamp')
            pred=decode(data['owners'],data['local_ids'],table)
    else:pred=np.zeros_like(gt,np.int32)
    info,_=assess(pred,gt,set())
    slots={v:k for k,v in table.items()};out={}
    for label,row in info.items():
        owner=row['owner'];mask=(gt>=0)&(pred==owner)
        out[label]=(slots[owner] if owner and np.sum(mask&(gt==label))>=.8*np.count_nonzero(mask) else None)
    return out


def state(ids):
    return 'missing' if None in ids else 'stable' if ids[0]==ids[1] else 'switch'


def family(owner):
    return 'contrast' if owner.startswith('mask:part:contrast:') else 'native'


def audit(clip,native,treatment):
    manifest=json.loads((clip/'manifest.json').read_bytes())
    names={int(k):v for k,v in manifest['evaluation']['instances'].items()}
    matrix=defaultdict(Counter);changed=defaultdict(Counter);facts=[];persisted=Counter()
    for robot,rows in manifest['robots'].items():
        tables=[{},{}];last=None
        for row in rows:
            stamp=int(row['stamp_ns'])
            with np.load(clip/'evaluation'/row['path'],allow_pickle=False) as d:gt=d['labels']
            now=[clean(p/'rasters'/robot/f'{stamp}.npz',gt,t) for p,t in zip((native,treatment),tables)]
            if last:
                prev,prev_stamp=last
                if stamp<=prev_stamp:raise ValueError('Unordered timestamps')
                if now[0].keys()!=now[1].keys() or prev[0].keys()!=prev[1].keys():raise ValueError('Different visibility cohort')
                for label in sorted(now[0].keys()&prev[0].keys()):
                    source=(prev[0][label],now[0][label]);revised=(prev[1][label],now[1][label])
                    a,b=state(source),state(revised);matrix[a][b]+=1
                    if a==b=='stable':persisted['same_name' if source==revised else 'renamed']+=1
                    if b=='switch':
                        changed[a][' -> '.join(map(family,revised))]+=1
                    if (a=='stable' and b!='stable') or b=='switch':
                        facts.append(dict(robot=robot,object=names[label],previous_stamp=prev_stamp,stamp=stamp,
                                          stock_owners=source,stock_state=a,treatment_owners=revised,treatment_state=b))
            last=now,stamp
    states=('stable','switch','missing')
    return dict(paired_transitions=sum(sum(d.values()) for d in matrix.values()),
                row_stock_column_treatment={a:{b:matrix[a][b] for b in states} for a in states},
                names_on_both_stable=persisted,treatment_switch_by_stock_state_and_owner_family=changed,
                every_treatment_switch_or_previous_stability_loss=facts)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip',type=Path);p.add_argument('stock_arm',type=Path)
    p.add_argument('treatment_arm',type=Path);p.add_argument('--out',required=True,type=Path);a=p.parse_args()
    v=audit(a.clip,a.stock_arm,a.treatment_arm)
    with a.out.open('x') as out:json.dump(v,out,indent=2,allow_nan=False);out.write('\n')

"""Oracle-seeded *one-step* diagnostic, NOT native tracker or shared-ID quality.

python simulation/gazebo/probes/score_warp_geometry.py /tmp/CLIP --out /tmp/NEW_result.json

Both arms start each pair afresh with previous-frame evaluator IDs. The motion
arm gets only metric depth, K and the *estimated* wheel pose as additional inputs.
Current GT is used strictly for scoring. Ignore current void; retain holes and
newly exposed regions in the recall denominator. Scores are pixel-weighted unless
explicitly marked macro. Truth raster pixel (j,i) is original pixel (4*j,4*i).
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SIM.parents[1]/'crossmaps_dino_experimental'))
from collab_frame_warp import warp_labels


def ratio(n,d):
    return float(n/d) if d else None


def metrics(cm, ids):
    """Axes GT by predicted. Column 0 abstains, row/col 1 generic structure."""
    i=np.asarray(ids,dtype=int)+1
    tp=cm[i,i].sum(); observations=cm[i,:].sum(); predictions=cm[:,i].sum()
    return dict(correct=int(tp),true_pixels=int(observations),predicted_pixels=int(predictions),
                precision=ratio(tp,predictions),recall=ratio(tp,observations),
                IoU=ratio(tp,observations+predictions-tp))


def score(root):
    root=Path(root)
    m=json.loads((root/'manifest.json').read_text())
    names={int(k):v for k,v in m['evaluation']['instances'].items()}
    ids=sorted(names)
    if not ids or ids[0]<1 or ids[-1]>4096: raise ValueError('Invalid oracle instance inventory')
    n=ids[-1]+2; s=int(m['evaluation']['stride'])
    if not 1<=s<=32: raise ValueError('Invalid sampling grid')
    groups={}
    pots=[k for k in ids if names[k].startswith('tile_atrium/terracotta_')]
    props=[k for k in ids if not names[k].startswith('architecture/')]
    def observe(group,gt,preds):
        state=groups.setdefault(group,dict(count=0,cm={arm:np.zeros((n,n),np.int64) for arm in preds},
                                            prominent=np.zeros(n,np.int64)))
        state['count']+=1
        # All positive physical IDs and generic structure (1) are scoreable.
        keep=gt>0
        state['prominent']+=np.bincount(gt[keep],minlength=n)>=max(12,gt.size*.005)
        for arm,p in preds.items():
            idx=(gt[keep].astype(np.int64)*n+p[keep])
            state['cm'][arm]+=np.bincount(idx,minlength=n*n).reshape(n,n)
    for r,rows in m['robots'].items():
        prev=None
        for row in rows:
            with np.load(root/row['path'],allow_pickle=False) as f:
                depth=f['depth'][::s,::s]; K=f['K'].astype(float); K[:2,:]/=s
                T=f['T_local_camera']; stamp=int(f['stamp_ns'])
            if stamp!=row['stamp_ns']: raise ValueError('Source clock mismatch')
            with np.load(root/'evaluation'/row['path'],allow_pickle=False) as g:
                gt=np.maximum(g['labels'].astype(np.int32)+1,0); true_pose=g['T_world_camera']
            if gt.shape!=depth.shape or gt.max()>=n: raise ValueError('Oracle grid or ID mismatch')
            if prev is not None:
                pz,pK,pT,pgt,pts,prev_world=prev
                if stamp<=pts: raise ValueError('Out-of-order capture')
                preds=dict(hold=pgt,depth_warp=warp_labels(pgt,pz,pK,pT,depth,K,T))
                # This stratifier uses truth only after prediction, not as pose input.
                delta=prev_world[:3,:3].T@true_pose[:3,:3]
                angle=np.degrees(np.arccos(np.clip((np.trace(delta)-1)/2,-1.,1.)))
                motion=(np.linalg.norm(prev_world[:3,3]-true_pose[:3,3])>=.010 or angle>=1.)
                for g in ('all','moving' if motion else 'almost_still',r): observe(g,gt,preds)
            prev=(depth,K,T,gt,stamp,true_pose)
    output={}
    for group,state in groups.items():
        frequent=[k for k in ids if state['prominent'][k+1]>0]
        arms={}
        for arm,cm in state['cm'].items():
            pidx=np.asarray(pots,dtype=int)+1; sub=cm[np.ix_(pidx,pidx)]
            leak=int(sub.sum()-sub.trace()); tot=int(cm[pidx,:].sum())
            assigned=cm[:,1:].sum(); known=cm.sum(); correct=cm.trace()
            inst={names[k]:metrics(cm,[k]) for k in set(frequent+pots+[j for j in ids if names[j] in (
                'tile_atrium/potting_crate','tile_atrium/watering_can')])}
            fprops=[k for k in frequent if k in props]
            ious=[metrics(cm,[k])['IoU'] for k in fprops]
            arms[arm]=dict(known_pixels=int(known),assigned_known_pixels=int(assigned),
                           correct=int(correct),accuracy_including_abstentions=ratio(correct,known),
                           precision_on_assigned_known_pixels=ratio(correct,assigned),
                           coverage=ratio(assigned,known),all_physical_IDs=metrics(cm,ids),
                           all_props=metrics(cm,props),prominent_prop_macro_IoU=float(np.mean(ious)) if ious else None,
                           prominent_prop_count=len(fprops),per_instance=inst,pot_to_wrong_pot_pixels=leak,
                           true_pot_pixels=tot,pot_to_wrong_pot_fraction=ratio(leak,tot))
        output[group]=dict(frame_pairs=state['count'],arms=arms)
    return dict(schema=1,kind='oracle_seeded_one_step_transport_not_detector_or_tracking_result',
                note='Both arms reset to the previous GT raster on every pair; current GT unknown excluded, abstentions count against recall. Prop IDs include fixtures but exclude architecture. Per-instance rows include any ID above 0.5% of a target raster once plus the named atrium test items.',
                motion='Independent scoring-only truth change >=1 cm translation OR >=1 degree rotation.',
                source=str(root.resolve()),grid_stride=s,groups=output)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip',type=Path);p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    data=score(args.clip)
    with args.out.open('x') as out: json.dump(data,out,sort_keys=True,allow_nan=False)
    for group,row in data['groups'].items():
        print(group, row['frame_pairs'],{k:{m:None if v[m] is None else round(v[m],4) for m in ['accuracy_including_abstentions','precision_on_assigned_known_pixels','prominent_prop_macro_IoU']} for k,v in row['arms'].items()})

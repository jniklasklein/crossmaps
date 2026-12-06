"""Revisit exactly the same measured surface pixels with differently sized evidence sets.

The predictor sees archived RGB-D, source pixel owners, automatic confirmed
memberships and *estimated* poses at route cutoff. Only the final scorer opens
Gazebo geometry/poses. This is a fixed-graph boundary ablation, not a live
claim about when a parent ID or pose first became available.
"""
import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

from score_recorded_shared_ids import (APP, meeting_pair, original_camera,
                                       raster_table, terminal_snapshot)
from collab_geometry import valid_transform
from collab_shared_projection import _label_styles, projection_from_keyframe, projection_step
from collab_camera_archive import EXACT


@dataclass
class Sample:
    fid: str
    robot: str
    stamp: int
    pose: np.ndarray
    xyz: np.ndarray
    code: np.ndarray
    shape: tuple
    stride: int

    def args(self):
        return self.fid,self.robot,self.pose[:3,3],self.xyz,self.code,self.pose[:3,2]


def membership(snap):
    groups={m['id']:g['id'] for g in snap['global_entities'] for m in g['members']}
    effective={}
    for e in snap['entity_links']:
        if e['state']=='accepted' and all(e.get(k) is True for k in ('active','alignment_valid','compatible_current')):
            a,b=e['members']
            if groups[a]!=groups[b]:raise ValueError('effective link has two identities')
            effective.update({a:groups[a],b:groups[b]})
    return effective


def load(d, stride, *, scheduled_pair=True):
    index=json.loads((d/'probe-keyframe-truth.json').read_bytes())
    snap=terminal_snapshot(d,index)
    raw=(d/'probe-estimator-cutoff.json').read_bytes()
    digest=hashlib.sha256(raw).hexdigest()
    cutoff=json.loads(raw)
    if (digest!=index['estimator_cutoff_sha256'] or cutoff['run_id']!=d.name
            or cutoff['manually_edited'] is not False or set(index['frames'])!=set(cutoff['frames'])):
        raise ValueError('Incomplete or edited estimated geometry')
    peers=membership(snap)
    gids={g:i for i,g in enumerate(sorted(set(peers.values())),1)}
    locals_={};rows=[]
    # Do not retain or consult the truth transforms in the prediction path.
    ids={fid:{k:f[k] for k in ('robot','stamp_ns')} for fid,f in index['frames'].items()}
    for fid,(src,sm,stamp,tf) in cutoff['frames'].items():
        p=cutoff['packets'][sm]
        if not p['aligned'] or fid not in p['keyframe_ids']:raise ValueError('unaligned or missing submap')
        T=valid_transform(p['T_world_submap'])@valid_transform(tf)
        f=original_camera(d,ids,fid)
        if (f['source_id'],f['submap_id'],f['stamp_ns'])!=(src,sm,stamp):raise ValueError('capture mismatch')
        ras=projection_from_keyframe(f,0.)
        if ras is None or ras.evidence_kind!=EXACT:raise ValueError('exact pixel owners required')
        step=projection_step(f['depth'].shape)
        if stride%step:raise ValueError('unregistered sampling stride')
        slots,idx,_,styles=_label_styles(ras,raster_table(f,ras,peers))
        codes=[]
        for slot,s in zip(slots,styles):
            number=0
            if s and s[2]:number=gids[s[2]]
            elif slot>0 and s and s[0].startswith('Local '):
                # Positive native owner slots are confident; negative and
                # conflict/unknown slots cannot veto a measured parent.
                eid=ras.local_ids[slot-1] if ras.local_ids else str(slot)
                number=locals_.setdefault((src,eid),-1-len(locals_))
            codes.append(number)
        code=np.array(codes,np.int32)[idx[::stride//step,::stride//step]].ravel()
        K=f['K'];z=f['depth'][::stride,::stride]
        v,u=np.indices(z.shape,dtype=np.float32)*stride
        y=(v-K[1,2])/K[1,1];x=(u-K[0,2]-K[0,1]*y)/K[0,0]
        xyz=(np.stack((x*z,y*z,z),axis=-1).reshape(-1,3)@T[:3,:3].T+T[:3,3]).astype(np.float32)
        xyz[(~np.isfinite(z)|(z<.18)|(z>7.)).ravel()]=np.nan
        rows.append(Sample(fid,f['robot_id'],stamp,T,xyz,code,z.shape,stride))
    rows.sort(key=lambda r:(r.stamp,r.robot,r.fid))
    if not scheduled_pair:return rows,gids,(),digest
    rv=meeting_pair(json.loads((d/'route.json').read_bytes())['windows'],ids,'tile_atrium')
    if not rv:raise ValueError('No actual atrium midpoint')
    return rows,gids,rv[1:],digest


def predict(rows,pair):
    from collab_boundary_consensus import BoundaryConsensus
    both=BoundaryConsensus(voxel_m=.04)
    own={r:BoundaryConsensus(voxel_m=.04) for r in {v.robot for v in rows}}
    pred={};checkpoints={}
    stages={round(len(rows)*q):str(int(q*100))+'%' for q in (.25,.50,.75,.90,.95,1.)}
    for i,r in enumerate(rows,1):
        args=r.args()
        pred[r.fid]={'unmodified':r.code,'past_own':own[r.robot].refine(*args)[0],
                     'past_both':both.refine(*args)[0]}
        both.observe(*args);own[r.robot].observe(*args)
        if i in stages:
            for p in rows:
                if p.fid not in pair:continue
                vetoed=both.refine(*p.args())[0]
                support=both.inspect(*p.args())['independent_support']
                checkpoints.setdefault(stages[i],{})[p.fid]={
                    'veto':vetoed,'core2':np.where((vetoed>0)&(support>=2),vetoed,0)}
    ballots={}
    for r in rows:
        own_base=own[r.robot].refine(*r.args())[0]
        pred[r.fid]['all_own']=own_base
        pred[r.fid]['all_own_core2']=np.where((own_base>0)&
            (own[r.robot].inspect(*r.args())['independent_support']>=2),own_base,0)
        base=both.refine(*r.args())[0]
        pred[r.fid]['all_both']=base
        # Separate confidence layers. Pixels not in the core are still part of
        # the original noisy measurement; they haven't been assigned to a rival.
        audit=both.inspect(*r.args())
        for k in (2,3):
            pred[r.fid][f'all_both_core{k}']=np.where(
                (base>0)&(audit['independent_support']>=k),base,0)
        if r.fid in pair:ballots[r.fid]=audit
    return pred,checkpoints,both.stats(),ballots


def counts(code,truth,lookup):
    predicted=lookup[np.maximum(code,0)]
    result={}
    for label in np.unique(np.concatenate((truth,predicted))):
        if label<=0:continue
        good=truth==label;paint=predicted==label
        result[int(label)]=np.array([np.count_nonzero(paint&good),np.count_nonzero(paint&(truth>=0)),
                                     np.count_nonzero(good)],dtype=np.int64)
    return result


def ratios(v):
    tp,p,g=map(int,v);q=lambda a,b:round(a/b,6) if b else None
    return dict(correct=tp,painted_known=p,visible=g,coverage=q(tp,g),precision=q(tp,p),iou=q(tp,p+g-tp))


def scorer(d,baseline,rows,gids,pair,pred,checkpoints,ballots):
    # Class attribution is *fixed for every arm* using the previous independent
    # camera audit's bilateral majority on the unmodified archived labels.
    # It never selects what an owner should paint. Held-out run still required.
    from object_truth import ObjectTruth
    gt=json.loads((d/'probe-keyframe-truth.json').read_bytes())['frames']
    report=json.loads(baseline.read_bytes())
    if (report['run']!=d.name or report['frame_ids_sha256']!=hashlib.sha256('\n'.join(sorted(gt)).encode()).hexdigest()
            or report['frozen_truth_sha256']!=hashlib.sha256((d/'probe-keyframe-truth.json').read_bytes()).hexdigest()):
        raise ValueError('Baseline class attribution is from a different run/cohort')
    judge=ObjectTruth.from_sdf(d/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    inv={v:k for k,v in judge.instances.items()};groups=report['objects']
    lookup=np.zeros(max(gids.values(),default=0)+1,dtype=np.int32)
    audit=report['same_capture_pixel_cohort']['independent_camera_ids']['group_audit']
    for gid,code in gids.items():
        name=audit.get(gid,{}).get('pooled_bilateral_name')
        lookup[code]=inv.get(name,0)
    crate='tile_atrium/potting_crate';can='tile_atrium/watering_can'
    adj={n for n in inv if n.startswith('tile_atrium/') and (n.endswith('/bench') or '/terracotta_' in n)}
    requested={crate,can,*adj}
    totals={};pair_res={};curve={};explanations={};changed=Counter();unmapped=Counter()
    named_counts={};goodnames={n for n in groups if inv[n] in lookup}
    for r in rows:
        with np.load(APP/'.runtime'/'collaboration'/('benchmark-'+d.name)/'evidence'/('frame-'+r.fid+'.npz'),
                     allow_pickle=False) as z:
            truth=judge.label(z['depth'],z['K'],np.asarray(gt[r.fid]['T_world_camera']),stride=r.stride).ravel()
        if len(truth)!=len(r.code):raise ValueError('Grid mismatch')
        def target_metrics(code):
            result=counts(code,truth,lookup)
            out={n:ratios(result.get(inv[n],[0,0,0])) for n in sorted(requested)}
            colored=(lookup[np.maximum(code,0)]==inv[crate])&(truth>=0)
            ids,nums=np.unique(truth[colored],return_counts=True)
            out['crate_paints_by_actual_object']={judge.instances.get(int(k),'<structure>'):int(v) for k,v in zip(ids,nums)}
            return out
        for arm,code in pred[r.fid].items():
            if ((code>0)&(code!=r.code)).any():raise ValueError('Boundary veto may not add/reassign an ID')
            removed=(r.code>0)&(code!=r.code)&(truth>=0)
            changed[arm]+=int(removed.sum());unmapped[arm]+=int((removed&(lookup[np.maximum(r.code,0)]==0)).sum())
            t=totals.setdefault(arm,{})
            for lab,v in counts(code,truth,lookup).items():t[lab]=t.get(lab,0)+v
            if r.fid in pair:pair_res.setdefault(r.robot,{})[arm]=target_metrics(code)
        if r.fid in pair:
            for stage,cp in checkpoints.items():curve.setdefault(stage,{})[r.robot]={
                arm:target_metrics(code) for arm,code in cp[r.fid].items()}
            original=pred[r.fid]['unmodified']
            paint=lookup[np.maximum(original,0)]==inv[crate]
            diag=ballots[r.fid]
            cohorts={'actual_crate':paint&(truth==inv[crate]),
                     'actually_bench':paint&(truth==inv['tile_atrium/bench']),
                     'actually_pot':paint&np.isin(truth,[inv[n] for n in adj if '/terracotta_' in n])}
            breakdown={}
            for name,mask in cohorts.items():
                if not mask.any():continue
                breakdown[name]=dict(pixels=int(mask.sum()),**{key:{
                    'at_least_one':int(np.count_nonzero(v[mask]>=1)),
                    'at_least_two':int(np.count_nonzero(v[mask]>=2)),
                    'max':int(v[mask].max())} for key,v in diag.items()})
            explanations[r.robot]=breakdown
    for a,t in totals.items():
        named_counts[a]={n:ratios(t.get(inv[n],[0,0,0])) for n in sorted(groups)}
    summary={}
    for a,t in totals.items():
        named=lambda ns:ratios(sum((t.get(inv[n],0) for n in ns),np.zeros(3,dtype=np.int64)))
        summary[a]={role:named({n for n,s in groups.items() if s['role']==role}) for role in ('furnishing','wall','floor')}
        summary[a]['previously_named_furnishings']=named({n for n in goodnames if groups[n]['role']=='furnishing'})
        summary[a]['withdrawn_known_shared_pixels']=changed[a]
        summary[a]['withdrawn_unattributed_known_pixels']=unmapped[a]
    return dict(attribution='Fixed unmodified full-drive bilateral-majority names from prior camera audit. '
                'No estimator input or post-hoc remapping. Ambiguous names do not earn IoU. Counts on known pixels only.',
        projected_as_named_furnishings=sorted(n for n in goodnames if groups[n]['role']=='furnishing'),
        arms=summary,objects=named_counts,midpoint=pair_res,fixed_midpoint_evidence_fraction=curve,
        midpoint_crate_ballots=explanations)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('baseline',type=Path)
    p.add_argument('--stride',type=int,default=4,choices=(4,8,12,16));p.add_argument('--output',required=True,type=Path)
    a=p.parse_args()
    if a.output.exists() or '.runtime' in a.output.resolve().parts:p.error('Choose a new result outside recording storage')
    d=a.run.resolve();rows,gids,pair,digest=load(d,a.stride)
    print('Exact frozen captures loaded:',len(rows),'native sample stride',a.stride,flush=True)
    predictions,checkpoints,stats,ballots=predict(rows,pair)
    print('Predictions frozen; scoring with Gazebo now.',flush=True)
    report=scorer(d,a.baseline,rows,gids,pair,predictions,checkpoints,ballots)
    out=dict(schema=1,run=d.name,protocol=__doc__.strip(),estimator_sha256=digest,stride=a.stride,
             captures=len(rows),pair=pair,voxel_m=.04,stats=stats,**report)
    with a.output.open('x') as f:json.dump(out,f,indent=2,allow_nan=False)
    print(json.dumps(report['arms'],indent=1))


if __name__=='__main__':main()

"""Evaluator only. Grade sealed boundary proposals, never infer or publish an ID.

python grade_peer_boundaries.py CLIP PRED_DIR OUT
All saved target masks participate; no cherry-picking of edited regions. Macro
means give each visible GT instance/capture one opportunity, unmatched = zero.
An unresolved split remainder is still a predicted mask under its original name.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

import peer_boundary_replay as runner
from peer_boundary_output import apply_edits
import registered_object_support as reg


_CROSS=cv2.getStructuringElement(cv2.MORPH_CROSS,(3,3))
_MAPPER_DIR=str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental')


def _assignment(a):
    # Use the same rectangular maximum-weight Hungarian implementation as the
    # frozen local scorer; the mapper environment need not install SciPy.
    if _MAPPER_DIR not in sys.path:sys.path.insert(0,_MAPPER_DIR)
    from crossmaps_v2_node import maximum_weight_assignment
    pairs=maximum_weight_assignment(a)
    if not pairs:return np.array([],int),np.array([],int)
    i,j=zip(*pairs);return np.asarray(i),np.asarray(j)


def _dilate(m):return cv2.dilate(m.astype(np.uint8),_CROSS).astype(bool)


def interior_boundary(m,known):
    # Unknown pixels and image borders do not create an object boundary.
    return m&known&_dilate(~m&known)


def boundary_f1(a,b,known):
    x=interior_boundary(a,known);y=interior_boundary(b,known)
    if not x.any() or not y.any():return 0.
    p=np.count_nonzero(x&_dilate(y))/x.sum();r=np.count_nonzero(y&_dilate(x))/y.sum()
    return float(2*p*r/(p+r)) if p+r else 0.


def neighbors(gt,selected):
    pairs=set()
    for a,b in ((gt[:-1],gt[1:]),(gt[:,:-1],gt[:,1:])):
        keep=(a!=b)&(a>0)&(b>0)
        if keep.any():
            k=np.sort(np.column_stack((a[keep],b[keep])),axis=1)
            pairs.update((int(i),int(j)) for i,j in np.unique(k,axis=0) if i in selected and j in selected)
    return pairs


def metrics(gt,masks,names):
    known=gt>=0; vals,counts=np.unique(gt[gt>0],return_counts=True)
    classes=vals[counts>=12];nc=counts[counts>=12]
    n=int(gt.max(initial=0))+1
    predicted=[m for m in masks.values() if (known&m).sum()>=1]
    hits=np.zeros((len(classes),len(predicted)),float);size=[]
    for j,m in enumerate(predicted):
        labels=gt[known&m];size.append(len(labels))
        hits[:,j]=np.bincount(labels,minlength=n)[classes]
    iou=hits/(np.asarray(size)[None,:]+nc[:,None]-hits)
    gi,pi=_assignment(iou)
    max_iou=iou[gi,pi];valid=max_iou>0
    bf=sum(boundary_f1(predicted[j],gt==classes[i],known) for i,j in zip(gi[valid],pi[valid]))
    # PQ counts unmatched predicted masks as well as misses; generic background
    # is known and penalizes an over-large prediction in its IoU denominator.
    # Match the >=0.5 population first; masks can overlap on the proposal bank.
    pq_i,pq_j=_assignment((iou>=.5)*(len(classes)+1)+iou)
    pq=iou[pq_i,pq_j];pq=pq[pq>=.5]
    seq=Counter(evaluated_frames=1,eligible_instances=len(classes),predicted_masks=len(predicted),
                sum_iou=float(max_iou.sum()),iou50=int((max_iou>=.5).sum()),
                sum_boundary_f1=float(bf),pq50_matches=len(pq),sum_pq50_iou=float(pq.sum()))
    furn={int(x) for x in classes if not names[int(x)].startswith('architecture/')}
    dom={}
    if predicted:
        for i,k in enumerate(classes):
            j=int(np.argmax(iou[i]));qualifies=hits[i,j]>=12 and iou[i,j]>=.1
            if qualifies:dom[k]=(j,hits[i,j]>=.80*size[j])
    for a,b in neighbors(gt,furn):
        seq['image_neighbor_pairs']+=1
        if a not in dom or b not in dom:seq['neighbor_missing']+=1
        elif dom[a][0]==dom[b][0]:seq['neighbor_same_best_mask']+=1
        elif dom[a][1] and dom[b][1]:seq['neighbor_clean_separate']+=1
        else:seq['neighbor_distinct_mixed']+=1
    return seq


def summarize(stats):
    n=stats['eligible_instances'];den=stats['predicted_masks']+n
    return dict(**{k:int(stats[k]) for k in ('evaluated_frames','eligible_instances','predicted_masks','iou50',
                      'pq50_matches','image_neighbor_pairs','neighbor_missing','neighbor_same_best_mask',
                      'neighbor_clean_separate','neighbor_distinct_mixed')},
                one_to_one_mean_iou=stats['sum_iou']/n if n else None,
                one_to_one_mean_boundary_f1=stats['sum_boundary_f1']/n if n else None,
                pq50=2*stats['sum_pq50_iou']/den if den else None)


def pure(gt,m,names):
    labels=gt[m];known=labels[labels>=0];candidate=None;hits=0
    if len(known):
        vals,ns=np.unique(known,return_counts=True);i=int(ns.argmax());hits=int(ns[i])
        if vals[i]>0 and hits>=12 and hits>=.80*len(known):candidate=names[int(vals[i])]
    return dict(instance=candidate,known=len(known),support=hits,unknown=len(labels)-len(known))


def relation(gt,masks,names,kind):
    ends=[pure(gt,m,names) for m in masks];a,b=(x['instance'] for x in ends)
    if a is None or b is None:return ends,'unscorable','mixed_or_insufficient'
    same=a==b
    return ends,'correct' if same==(kind=='join') else 'wrong',kind+('_same' if same else '_distinct')


def injected_key(keys,kind):
    if kind=='split' and len(keys)==1 and keys[0].startswith('fault:under:'):return keys[0]
    if kind=='join' and len(keys)==2 and all(k.startswith('fault:over:') for k in keys):
        parts=[x.rpartition(':') for x in keys]
        if parts[0][0]==parts[1][0] and {p[2] for p in parts}=={'0','1'}:return parts[0][0]
    return None


def grade(clip,pred,out):
    m=runner.read(clip/'manifest.json');pr=runner.read(pred/'prediction.json');scored_files={};counts=Counter()
    if pr['manifest_sha256']!=reg.digest(clip/'manifest.json'):raise ValueError('Different clip')
    allowed={v['path'] for rows in m['robots'].values() for v in rows}; names={int(k):v for k,v in m['evaluation']['instances'].items()}
    targets=set(pr['targets']);saved=set(pr['target_files']);allrows=pr['hypotheses'];selected=pr['applied']
    if (len(targets)!=len(pr['targets']) or not targets<=allowed or not saved<=targets or
        (pr['challenge']=='none' and saved!=targets)):raise ValueError('Unsealed/incomplete target population')
    if len({json.dumps(x,sort_keys=True) for x in selected})!=len(selected) or any(
        x not in allrows or x['state']!='confirmed' for x in selected):raise ValueError('Selection not in confirmed ledger')
    for x in allrows:
        if x['target'] not in saved or x['evidence_sha256'] not in pr['mask_files']:raise ValueError('Unsealed proposal')
        if x['state']!=runner.verdict([v for _,v in x['later']]):raise ValueError('Invalid proposal state')
    gpath=clip/'evaluation/rasters.json';gh={}
    if 'rasters_sha256' in m['evaluation']:
        if reg.digest(gpath)!=m['evaluation']['rasters_sha256']:raise ValueError('Wrong truth bank')
        gh=runner.read(gpath)
    selected_sigs={json.dumps(r,sort_keys=True) for r in selected};graded=[];report=Counter();control=Counter();arm=Counter()
    fault_ids=set();fault_selected=set();fault_correct=set();fault_wrong=set();changed=[]
    by_rels=defaultdict(list)
    for rr in allrows:by_rels[rr['target']].append(rr)
    for t in sorted(saved):
        gtfile=clip/'evaluation'/t;file=pred/'targets'/t
        scored_files[t]=reg.digest(gtfile)
        if (gh and scored_files[t]!=gh[t]) or reg.digest(file)!=pr['target_files'][t]:raise ValueError('Modified target evidence')
        with np.load(gtfile,allow_pickle=False) as g,np.load(file,allow_pickle=False) as b:
            gt=g['labels'];keys=tuple(map(str,b['keys']));all_masks=np.unpackbits(b['bits'],axis=-1,count=int(b['width'])).astype(bool)
        if gt.ndim!=2 or len(set(keys))!=len(keys) or all_masks.shape!=(len(keys),*gt.shape):raise ValueError('Invalid bank shape')
        if any(int(i) not in names for i in np.unique(gt) if i>0):raise ValueError('Unknown GT ID')
        base=dict(zip(keys,all_masks));edits=[]
        for k in keys:
            if k.startswith('fault:under:'):fault_ids.add((t,k))
            if k.startswith('fault:over:'):fault_ids.add((t,k.rpartition(':')[0]))
        for rr in by_rels[t]:
            sig=rr['evidence_sha256'];file=pred/'masks'/(sig+'.npz')
            if reg.digest(file)!=pr['mask_files'][sig]:raise ValueError('Modified proposal pixels')
            with np.load(file,allow_pickle=False) as a:before,sides,bridge=a['before'],a['sides'],a['bridge']
            ks=rr['target_keys'];kind=rr['kind']
            if (before.dtype!=bool or sides.dtype!=bool or bridge.dtype!=bool or before.shape!=(len(ks),*gt.shape)
                or sides.shape!=(2,*gt.shape) or bridge.shape!=gt.shape or len(ks)!=(1 if kind=='split' else 2)
                or any(k not in base or not np.array_equal(base[k],v) for k,v in zip(ks,before))
                or runner.mask_digest(tuple(before)+tuple(sides)+(bridge,))!=sig):raise ValueError('Invalid proposal masks')
            ends,v,detail=relation(gt,sides,names,kind);key=injected_key(ks,kind);sel=json.dumps(rr,sort_keys=True) in selected_sigs
            # The sampled relationship and a whole-mask join are different claims.
            bgrade=relation(gt,before,names,kind)[1] if kind=='join' else None
            row=dict(target=t,peer=rr['peer'],reference=rr['reference'],pair=rr['pair'],kind=kind,
                     target_keys=ks,state=rr['state'],selected=sel,truth=v,relation=detail,side_truth=ends,
                     whole_source_join_truth=bgrade,exact_injected_fault=key)
            graded.append(row);report[kind+'/'+rr['state']+'/'+v]+=1
            if sel:
                edits.append((rr,sides,bridge))
                if key:
                    fk=(t,key);fault_selected.add(fk)
                    if v=='correct':fault_correct.add(fk)
                    elif v=='wrong':fault_wrong.add(fk)
        before=metrics(gt,base,names)
        if edits:
            revised,deltas=apply_edits(base,edits);counts.update(deltas);after=metrics(gt,revised,names)
            changed.append(dict(target=t,before=summarize(before),after=summarize(after)))
        else:after=before
        control.update(before);arm.update(after)
    if not fault_selected<=fault_ids:raise ValueError('Selected injected edit with wrong target key')
    counts.update(all_registered_targets=len(targets),evaluated_targets=len(saved),not_applicable_targets=len(targets-saved),
        unchanged_targets=len(saved)-len(changed),applied=len(selected),injected_faults=len(fault_ids),
        exact_injected_edits_selected=len(fault_selected),exact_injected_edits_correct=len(fault_correct),
        exact_injected_edits_wrong=len(fault_wrong))
    payload=dict(basis=pr['basis'],reference=pr['reference'],challenge=pr['challenge'],
        manifest_sha256=pr['manifest_sha256'],prediction_sha256=reg.digest(pred/'prediction.json'),
        scorer_sha256=reg.digest(Path(__file__)),target_truth_digest=hashlib.sha256(json.dumps(scored_files,sort_keys=True).encode()).hexdigest(),
        counts=dict(counts),metrics=dict(before=summarize(control),after=summarize(arm)),
        relation_counts=dict(report),hypotheses=graded,edited_targets=changed,
        method='Each unique saved target and every named GT instance with >=12 sites; architecture included. '
        'One-to-one maximum summed IoU on all known sites incl generic background, GT unmatched=0; '
        'boundary F1 uses the same assignment, one-grid-site tolerance and known-to-known edges. '
        'PQ50 additionally charges unmatched proposals. Image neighbors are touching GT furnishings; independently best masks require 12 hits and IoU >=.1; clean >=.8 known purity. '
        'Split keeps every unresolved original site. Join adds only currently observed unclaimed bridge. '
        'Relation correctness names both observed sides (>=12 support, >=.8 known purity); mixed, generic or insufficient remains unscorable. '
        'Injected success requires selecting exactly its altered target key(s) and independent physical instance evidence. A synthetic corruption is not itself GT.')
    reg.save(out,payload);return payload


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('clip','pred','out'):p.add_argument(k,type=Path)
    grade(**vars(p.parse_args()))

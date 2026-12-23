"""Blind paired comparison of the local recovery implementation against native camera IDs.

Run 'predict' for every route before 'grade'. The mapper sees only this rover's
capture-time RGB-D/odometry and frozen proposals/native ownership. No world
poses, participant names, labels, global links, or ground-truth object count.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

BASE = Path(__file__).resolve().parents[3] / 'crossmaps_dino_experimental'
sys.path.insert(0, str(BASE))
from preassign_shared import clip_order, load_capture

DEFAULT_PROOF = (Path(__file__).resolve().parents[1] / 'baselines/revisable-identities-20261207'
                 / 'local-parent-fixed-footage.json')


def load(p):
    return json.loads(p.read_bytes())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, data):
    with path.open('x') as out:
        json.dump(data, out, sort_keys=True, indent=2, allow_nan=False)
        out.write('\n')


def names_for_slots(ids, slots):
    names = tuple(map(str, ids))
    if names and (len(names) != len(set(names)) or '' in names):
        raise ValueError('Invalid ownership palette')
    return tuple(names[s-1] if names else str(s) for s in slots)


def unchanged_positives(a, names_a, b, names_b):
    """Compare local identity, not just integer >0, even when extending palettes."""
    if a.shape != b.shape or b.dtype.kind not in 'iu':
        return False
    valid = a > 0
    if np.any(b[valid] <= 0):
        return False
    if not valid.any():
        return True
    pairs = np.unique(np.stack((a[valid], b[valid]),axis=1),axis=0)
    return names_for_slots(names_a,pairs[:,0]) == names_for_slots(names_b,pairs[:,1])


def proof_for(cohort, proof, native):
    receipt=load(proof)[cohort]['receipt'];stored=receipt['inputs']
    existing=load(DEFAULT_PROOF)
    if cohort in existing and stored!=existing[cohort]['receipt']['inputs']:
        raise ValueError('Historical cohorts require their original reference input hashes')
    if cohort not in existing:
        if any(v['receipt']['inputs']['manifest_sha256']==stored['manifest_sha256'] for v in existing.values()):
            raise ValueError('Existing cohort reused under a new name')
        if receipt.get('native_record_sha256')!=sha(native/'record.json'):
            raise ValueError('New cohort requires a matching pre-inference native bank proof')
    return stored


def freeze_new_cohort(clip,native,control,cohort,out):
    """Seal independent capture and native perception inputs before prediction.

    An already registered route must use its published reference instead. This
    phase does not load the recovery predictor or open the judge's annotation
    payloads. Sim truth must never be smuggled into estimator payloads.
    """
    existing=load(DEFAULT_PROOF)
    if cohort in existing:raise ValueError('This route already has a published reference')
    m=load(clip/'manifest.json'); sha_m=sha(clip/'manifest.json')
    if any(v['receipt']['inputs']['manifest_sha256']==sha_m for v in existing.values()):
        raise ValueError('Cannot relabel an existing recorded route as new')
    frozen=load(native/'record.json');order=clip_order(m)
    if sha_m!=frozen['manifest_sha256'] or len(order)!=len(frozen['input_sha256']):
        raise ValueError('Not a complete matching frozen native recording')
    hashes={k:hashlib.sha256() for k in ('sensors','proposals','rasters','shared_inputs')};counts=Counter()
    def remember(k,path):
        x=sha(path);hashes[k].update(bytes.fromhex(x));counts[k]+=1
        return x
    for i,(stamp,r,p) in enumerate(order):
        if remember('sensors',clip/p)!=frozen['input_sha256'][i]:raise ValueError('Source frame mismatch')
        remember('shared_inputs',control/'shared_inputs'/p)
        with np.load(clip/p,allow_pickle=False) as sensor:
            frame=load_capture(control/'shared_inputs',r,stamp,sensor)
        if not frame['integration_allowed']:continue
        for channel,path in (('rasters',control/'rasters'/p),('proposals',native/'control/proposals'/p)):
            with np.load(path,allow_pickle=False) as bank:
                if int(bank['stamp_ns'])!=stamp:raise ValueError('Wrong capture stamp in '+channel)
            remember(channel,path)
    inputs={k:dict(identical_npz=counts[k],ordered_content_sha256=h.hexdigest()) for k,h in hashes.items()}
    inputs['manifest_sha256']=sha_m
    save(out,{cohort:dict(receipt=dict(inputs=inputs,native_record_sha256=sha(native/'record.json'),
        kind='newly sealed source bank; not a previous performance result'))})


def predict(clip, native, control, out, cohort, proof):
    from collab_object_recovery import ObjectRecovery
    code = BASE / 'collab_object_recovery.py'
    version = sha(code)
    if '.runtime' in out.resolve().parts or out.exists():
        raise ValueError('Use a NEW scratch output directory outside .runtime')
    out.mkdir(parents=True)
    frozen, m = load(native/'record.json'), load(clip/'manifest.json')
    order = clip_order(m)
    ref = proof_for(cohort,proof,native)
    if sha(clip/'manifest.json') != frozen['manifest_sha256'] or frozen['manifest_sha256']!=ref['manifest_sha256']:
        raise ValueError('Input cohort mismatch')
    if len(order)!=len(frozen['input_sha256']):
        raise ValueError('Incomplete frozen perception recording')
    digests = {k:hashlib.sha256() for k in ('sensors','proposals','rasters','shared_inputs','output')}
    counts = Counter(); timings = []; changed = Counter(); states = {}; diagnostics = Counter()
    def remember(k,path):
        h=sha(path);digests[k].update(bytes.fromhex(h));counts[k]+=1
        return h
    for i,(stamp,r,p) in enumerate(order):
        if remember('sensors',clip/p) != frozen['input_sha256'][i]:
            raise ValueError('Sensor payload mismatch')
        remember('shared_inputs',control/'shared_inputs'/p)
        with np.load(clip/p, allow_pickle=False) as sensor:
            f = load_capture(control/'shared_inputs',r,stamp,sensor)
        key=(r,f['session_id'])
        if key not in states:states[key]=ObjectRecovery()
        state=states[key]
        if not f['integration_allowed']:
            state.reset_continuity()
            continue
        raster, proposal = control/'rasters'/p, native/'control/proposals'/p
        remember('rasters',raster);remember('proposals',proposal)
        with np.load(raster,allow_pickle=False) as a, np.load(proposal,allow_pickle=False) as b:
            if int(a['stamp_ns'])!=stamp or int(b['stamp_ns'])!=stamp: raise ValueError('Frame mismatch')
            raw,ids = a['owners'],tuple(map(str,a['local_ids']))
            step=int(b['step'])
            masks=np.unpackbits(b['bits'][:96],axis=-1,count=int(b['width'])).astype(bool)
        raw.setflags(write=False)
        start=time.perf_counter_ns()
        pred, names = state.observe(stamp=stamp,depth=f['depth'],K=f['K'],pose=f['T_local_camera'],bgr=f['rgb'],
                                    owners=raw,local_ids=ids,masks=masks,step=step,calibration=f['calibration_id'])
        timings.append((time.perf_counter_ns()-start)/1e6)
        if not unchanged_positives(raw,ids,pred,names):raise ValueError('Removed or changed a confident native owner')
        # Shipping contract: neither pixel nor palette identity of any
        # unresolved *native* assignment may be upgraded by the overlay.
        tentative=raw<-1
        if not np.array_equal(raw[tentative],pred[tentative]):
            raise ValueError('Changed native tentative ownership')
        slots=-np.unique(raw[tentative])-1
        if names_for_slots(ids,slots)!=names_for_slots(names,slots):
            raise ValueError('Changed a native tentative palette entry')
        for field,selector in (('untouched',raw==0),('unassigned',raw==-1),('tentative',raw<-1)):
            changed[field] += int(np.count_nonzero(selector & (pred>0)))
        for k,v in state.diagnostics.items():
            if isinstance(v,(int,float)) and np.isfinite(v):diagnostics[k] += v
        dst = out/'recovery'/'rasters'/p;dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open('xb') as fd:np.savez_compressed(fd,owners=pred,local_ids=np.asarray(names,str),stamp_ns=stamp)
        remember('output',dst)
    if sha(code)!=version: raise ValueError('Predictor changed during replay')
    hashes={k:dict(identical_npz=counts[k],ordered_content_sha256=h.hexdigest()) for k,h in digests.items()}
    for k in ('sensors','proposals','rasters','shared_inputs'):
        if hashes[k]!=ref[k]:raise ValueError('Source bytes changed: '+k)
    receipt=dict(cohort=cohort,manifest_sha256=frozen['manifest_sha256'],predictor_sha256=version,
                 immutable_native='positive and tentative owners preserved',
                 input_output=hashes,n_frames=len(order),mapped_frames=len(timings),newly_positive_sites=changed,
                 kernel_ms={'mean':float(np.mean(timings)),'p50':float(np.median(timings)),
                            'p95':float(np.percentile(timings,95))},diagnostic_sums=diagnostics)
    save(out/'receipt.json',receipt)


def lifetime_iou(hist, furniture_ids):
    """One local ID may correspond to at most one true object on the WHOLE tape.

    All judged pixels of a selected ID on background or a neighbor penalize its
    IoU. Source IDs may never be matched across different rovers. Assignment
    maximizes summed IoU rather than pixel count to avoid a floor-area metric.
    """
    from crossmaps_v2_node import maximum_weight_assignment
    h=np.asarray(hist)
    selected=np.flatnonzero(h.sum(axis=1)>=12)
    selected=selected[selected!=0]
    if not len(selected):return {}
    overlap=h[selected,1:]
    union=h[selected].sum(axis=1)[:,None]+h[:,1:].sum(axis=0)[None,:]-overlap
    score=np.divide(overlap,union,out=np.zeros_like(overlap,dtype=float),where=union>0)
    vals=np.zeros(len(selected),dtype=float)
    for r,c in maximum_weight_assignment(score):
        vals[r]=score[r,c]
    return {str(k):float(v) for k,v in zip(selected,vals) if k in furniture_ids}


def grade_lifetime(clip, arms):
    from compare_warp_camera_ids import decode
    manifest=load(clip/'manifest.json')
    names={int(k):v for k,v in manifest['evaluation']['instances'].items()}
    furn={k for k,v in names.items() if not v.startswith('architecture/')}
    result={}
    for arm,root in arms.items():
        objects={}
        for r,rows in manifest['robots'].items():
            table={};hist=np.zeros((max(names)+1,1),np.int64)
            for frame in rows:
                p=frame['path']
                with np.load(clip/'evaluation'/p,allow_pickle=False) as z:gt=z['labels']
                if (root/'rasters'/p).exists():
                    with np.load(root/'rasters'/p,allow_pickle=False) as z:
                        pred=decode(z['owners'],z['local_ids'],table)
                else:pred=np.zeros_like(gt,dtype=np.int32)
                keep=gt>=0
                cols=len(table)+1
                if hist.shape[1]<cols:hist=np.pad(hist,((0,0),(0,cols-hist.shape[1])))
                flat=gt[keep].astype(np.int64)*cols+pred[keep]
                hist+=np.bincount(flat,minlength=hist.size).reshape(hist.shape)
            objects[r]=lifetime_iou(hist,furn)
        vals=[x for robot in objects.values() for x in robot.values()]
        result[arm]=dict(scored_furnishing_rover_targets=len(vals),macro_iou=float(np.mean(vals)) if vals else None,
                         one_to_one_lifetime_iou50=sum(i>=.50 for i in vals))
    return result


def grade(clip, control, out, path):
    # Only this separate command opens the independent Gazebo oracle.
    from replay_local_parents import view_score
    from score_preassignment_dense import local
    receipt=load(out/'receipt.json')
    if sha(clip/'manifest.json')!=receipt['manifest_sha256']:raise ValueError('Wrong judge/tape')
    order=clip_order(load(clip/'manifest.json'))
    arms={'control':control, 'recovery':out/'recovery'}
    for name,root in arms.items():
        h=hashlib.sha256();n=0
        for _,_,p in order:
            raster=root/'rasters'/p
            if raster.exists():h.update(bytes.fromhex(sha(raster)));n+=1
        expected=receipt['input_output']['rasters' if name=='control' else 'output']
        if h.hexdigest()!=expected['ordered_content_sha256'] or n!=expected['identical_npz']:
            raise ValueError('Predictions changed since inference: '+name)
    view=view_score(clip,arms)
    lifetimes=grade_lifetime(clip,arms)
    result={}
    for name,root in arms.items():
        l=local(clip,root);v=view[name]
        result[name]=dict(clean=l['by_class'],changed_view=v['transitions'].get('changed_view',{}),
            reappearance=v['transitions'].get('reappearance',{}),near_stationary=v['transitions'].get('near_stationary',{}),
            blind_new_or_fixed_neighbor_joins=v['new_or_repaired_neighbor_joins'],
            neighbor_state_changes=v['neighbor_state_changes'],all_neighbors=l['all_furnishing_image_neighbors']['global_views'],
            pot_pairs=l['lifetime_pure_pot_pairs'],pots_same_dominant=l['neighbor']['same_dominant_pot_pairs'],
            multiple_target_persistent_local_ids=v['owners_clean_on_multiple_objects_twice'],
            lifetime=lifetimes[name],changed_view_delta=Counter(x['was']+' -> '+x['now'] for x in v['changed_view_transitions_differing_from_control']),
            losses_of_previously_stable=[dict(object=x['object'],robot=x['robot'],stamp=x['current_stamp_ns'],now=x['now'])
                for x in v['changed_view_transitions_differing_from_control'] if x['was']=='same_clean_id'])
    save(path,dict(receipt=receipt,score=result))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['freeze','predict','grade','combine','verify-repeat'])
    p.add_argument('--clip',type=Path);p.add_argument('--native',type=Path);p.add_argument('--control',type=Path)
    p.add_argument('--cohort');p.add_argument('--out',type=Path,required=True)
    p.add_argument('--proof',type=Path,default=DEFAULT_PROOF);p.add_argument('--report',type=Path)
    p.add_argument('--scores',type=Path,nargs='+')
    a=p.parse_args()
    if a.action=='verify-repeat':
        if not a.scores or len(a.scores)<2:p.error('--scores needs at least two prediction receipt.json files')
        runs=[load(path) for path in a.scores]
        fields=('cohort','manifest_sha256','predictor_sha256','input_output','mapped_frames','newly_positive_sites')
        if any(run[key]!=runs[0][key] for run in runs for key in fields):
            raise ValueError('Input cohort, predictor or per-frame output bytes changed')
        summary={k:runs[0][k] for k in fields}
        summary.update(note='Prediction kernel only, not whole system latency; times depend on competing host work.',
                       kernel_ms_runs=[r['kernel_ms'] for r in runs])
        save(a.out,summary)
    elif a.action=='combine':
        if not a.scores:p.error('--scores required')
        docs=[load(path) for path in a.scores]
        if len(set(d['receipt']['predictor_sha256'] for d in docs))!=1: raise ValueError('Predictors differ')
        by_route={d['receipt']['cohort']:d for d in docs}
        if len(by_route)!=len(docs):raise ValueError('Duplicate route')
        save(a.out,dict(schema=1,interpretation='Frozen, source-local evidence. Scored pair-views are not distinct physical objects. Lifetime IoU = one local ID per physical object, per rover, on the full tape; macro pixel IoU includes generic structure as false positive area. Native shared payloads are read only.',routes=by_route))
    elif not a.clip or not a.control:p.error('--clip and --control required')
    elif a.action=='freeze':
        if not a.native or not a.cohort:p.error('--native and --cohort required')
        freeze_new_cohort(a.clip,a.native,a.control,a.cohort,a.out)
    elif a.action=='predict':
        if not a.native or not a.cohort:p.error('--native and --cohort required')
        predict(a.clip,a.native,a.control,a.out,a.cohort,a.proof)
    elif not a.report:p.error('--report required')
    else:grade(a.clip,a.control,a.out,a.report)

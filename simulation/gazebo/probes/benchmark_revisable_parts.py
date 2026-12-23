"""Causal, paired, source-local membership ablation. No Gazebo labels in predict.

predict CLIP NATIVE CONTROL C_ARM C_REFERENCE COHORT EXPERIMENT OUT
grade   CLIP CONTROL C_ARM OUT REPORT
combine REPORT_PER_ROUTE... OUTPUT

EXPERIMENT is the SHA256 of collab_revisable_parts.py, frozen *before* scoring.
C_ARM contains rasters/; C_REFERENCE is a published route bundle, score, or
receipt from benchmark_object_recovery. CONTROL contains the original native
rasters and unmodified peer inputs; NATIVE is the independently frozen model
bank. Scratch outputs must be new paths. One treatment state per source/session.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
from pathlib import Path
import time

import numpy as np

import benchmark_object_recovery as old
from preassign_shared import clip_order, load_capture


FROZEN_C = '4d2655c79e11b7fb3ac8676e85de67634cdda10581b08eecb4cafc506adacaf8'


def read_control(path, cohort):
    root = old.load(path)
    if 'routes' in root:
        root = root['routes'][cohort]
    r = root.get('receipt', root)
    if r['predictor_sha256'] != FROZEN_C or r['cohort'] != cohort:
        raise ValueError('Wrong frozen C policy or cohort')
    return r


def check_revision(raw, raw_ids, base, base_ids, out, ids):
    """Keep immutable positives by identity; distinguish resolution from rewriting evidence."""
    for arr in (raw, base, out):
        if arr.shape != raw.shape or arr.ndim != 2 or arr.dtype.kind != 'i':
            raise ValueError('Incompatible owner raster')
    if not old.unchanged_positives(raw, raw_ids, out, ids) or not old.unchanged_positives(base, base_ids, out, ids):
        raise ValueError('Existing positive ID was removed or rewritten')
    # This first experiment supports measured claims or abstention, not rewriting
    # the native tentative label into a *different tentative* label.
    unresolved = (base <= 0) & (out <= 0)
    if not np.array_equal(out[unresolved], base[unresolved]):
        raise ValueError('Unresolved native raster changed')
    uncertain = unresolved & (base < -1)
    slots = -np.unique(base[uncertain])-1
    if old.names_for_slots(base_ids,slots) != old.names_for_slots(ids,slots):
        raise ValueError('Tentative name changed without resolution')
    newly = (base <= 0) & (out > 0)
    # Validate additions' palette references even if neither input has named positives.
    old.names_for_slots(ids, np.unique(out[newly]))
    result = Counter(blank_to_owned=int(np.count_nonzero(newly & (base >= -1))))
    tentative = newly & (base < -1)
    if tentative.any():
        pairs, counts=np.unique(np.stack((-base[tentative]-1,out[tentative]),axis=1),axis=0,return_counts=True)
        for (src,dst),n in zip(pairs,counts):
            agrees=old.names_for_slots(base_ids,[src])==old.names_for_slots(ids,[dst])
            result['tentative_confirmed' if agrees else 'tentative_reassigned']+=int(n)
    return result


def time_summary(values):
    return dict(mean=float(np.mean(values)),median=float(np.median(values)),p95=float(np.percentile(values,95))) if len(values) else None


def predict(clip, native, control, base, reference, cohort, experiment, out, single_worker=False, competing_names=False):
    from collab_object_recovery import ObjectRecovery
    import collab_revisable_parts as parts
    fragment_code=Path(parts.__file__)
    if competing_names:
        import collab_competing_names as parts
    import cv2
    if single_worker:
        # On macOS GCD setNumThreads(1) still reports all cores. Zero disables
        # OpenCV's internal parallel regions and reports one available worker.
        cv2.setNumThreads(0)
        if cv2.getNumThreads()!=1:raise RuntimeError('OpenCV would not disable parallel regions')
    code = Path(parts.__file__)
    def check_code():
        if (old.sha(code)!=experiment or old.sha(old.BASE/'collab_object_recovery.py')!=FROZEN_C
            or (competing_names and old.sha(fragment_code)!='4ffd42a266ce6dd8d1ebde89f3b684285ca370a5dea014f00c819f58c06ae51e')):
            raise ValueError('Prediction policy is not the predeclared version')
    check_code()
    r=read_control(reference,cohort); pin=r['input_output']
    m=old.load(clip/'manifest.json'); fz=old.load(native/'record.json'); order=clip_order(m)
    if not(old.sha(clip/'manifest.json')==r['manifest_sha256']==fz['manifest_sha256']) or len(order)!=len(fz['input_sha256']):
        raise ValueError('Frozen clip mismatch')
    if out.exists() or '.runtime' in out.resolve().parts: raise ValueError('Choose a new scratch output')
    out.mkdir(parents=True)
    hs=defaultdict(hashlib.sha256);ns=Counter(); events=Counter(); states={};diag=Counter()
    def capture_digest(channel,path):
        val=old.sha(path);hs[channel].update(bytes.fromhex(val));ns[channel]+=1
        return val
    ct=[];rt=[]
    for i,(stamp,robot,rel) in enumerate(order):
        if capture_digest('sensors',clip/rel)!=fz['input_sha256'][i]:raise ValueError('Different sensor bytes')
        capture_digest('shared_inputs',control/'shared_inputs'/rel)
        with np.load(clip/rel,allow_pickle=False) as sensor:
            frame=load_capture(control/'shared_inputs',robot,stamp,sensor)
        key=robot,frame['session_id']
        if key not in states:states[key]=ObjectRecovery(),parts.RevisableParts()
        cr,pr=states[key]
        if not frame['integration_allowed']:
            cr.reset_continuity();pr.reset_continuity()
            continue
        pp=native/'control/proposals'/rel; xx=control/'rasters'/rel; bb=base/'rasters'/rel
        for k,v in (('proposals',pp),('native_rasters',xx),('rasters',bb)):capture_digest(k,v)
        with np.load(pp,allow_pickle=False) as props,np.load(xx,allow_pickle=False) as orig,np.load(bb,allow_pickle=False) as cp:
            if any(int(b['stamp_ns'])!=stamp for b in (props,orig,cp)):raise ValueError('Wrong capture')
            raw,ids=orig['owners'],tuple(map(str,orig['local_ids']))
            raster,names=cp['owners'],tuple(map(str,cp['local_ids']))
            step=int(props['step'])
            masks=np.unpackbits(props['bits'][:96],axis=-1,count=int(props['width'])).astype(bool)
        params=dict(stamp=stamp,depth=frame['depth'],K=frame['K'],pose=frame['T_local_camera'],bgr=frame['rgb'],
                    owners=raw,local_ids=ids,masks=masks,step=step,calibration=frame['calibration_id'])
        for v in (raw,raster,masks,params['depth'],params['K'],params['pose'],params['bgr']):v.setflags(write=False)
        t=time.perf_counter_ns()
        cn,cl=cr.observe(**params)
        ct.append((time.perf_counter_ns()-t)/1e6)
        if tuple(cl)!=names or not np.array_equal(cn,raster):
            raise ValueError('Recomputed C does not reproduce actual frozen IDs: '+rel)
        t=time.perf_counter_ns()
        new,new_ids=pr.observe(**params,base_owners=raster,base_ids=names)
        rt.append((time.perf_counter_ns()-t)/1e6)
        events.update(check_revision(raw,ids,raster,names,new,new_ids))
        for k,v in getattr(pr,'diagnostics',{}).items():
            if isinstance(v,(int,np.integer)):diag[k]+=int(v)
        dst=out/'recovery'/'rasters'/rel;dst.parent.mkdir(parents=True,exist_ok=True)
        with dst.open('xb') as fd:np.savez_compressed(fd,owners=new,local_ids=np.asarray(new_ids,str),stamp_ns=stamp)
        capture_digest('output',dst)
    check_code()
    bank={k:dict(ordered_content_sha256=h.hexdigest(),identical_npz=ns[k]) for k,h in hs.items()}
    for key,source in (('sensors','sensors'),('shared_inputs','shared_inputs'),('proposals','proposals'),
                       ('native_rasters','rasters'),('rasters','output')):
        if bank[key]!=pin[source]:raise ValueError('Input digest/count mismatch: '+key)
    old.save(out/'receipt.json',dict(schema=1,cohort=cohort,manifest_sha256=r['manifest_sha256'],predictor_sha256=experiment,
             native_record_sha256=old.sha(native/'record.json'),control_reference_sha256=old.sha(reference),
             baseline_predictor_sha256=FROZEN_C,input_output=bank,captures=len(order),mapped=len(ct),
             fragment_predictor_sha256=old.sha(fragment_code),competing_names=competing_names,
             newly_positive_sites=events,diagnostic_sums=diag,opencv_workers=cv2.getNumThreads(),kernel_ms=dict(control=time_summary(ct),
             incremental=time_summary(rt),combined=time_summary(np.asarray(ct)+rt)),
             timing_scope='Per-frame control and incremental CPU estimation on the same host/tape; excludes model inference, rendering and transport.'))


def leave_capture_out(hist, here):
    """Independently name a positive owner from its *other* captures on this tape."""
    residual=hist-here
    if not residual:return None
    label,n=residual.most_common(1)[0]
    return label if label>0 and n>=12 and n>=.8*sum(residual.values()) else None


def audit_additions(clip, base, arm, m):
    """Judge newly owned pixels independently; generic background counts against purity."""
    names={int(k):v for k,v in m['evaluation']['instances'].items()}
    total=defaultdict(Counter); records=[]
    for stamp,r,p in clip_order(m):
        if not (arm/'rasters'/p).exists():continue
        with np.load(clip/'evaluation'/p,allow_pickle=False) as g,np.load(base/'rasters'/p,allow_pickle=False) as c,np.load(arm/'rasters'/p,allow_pickle=False) as a:
            gt=g['labels']; b=c['owners']; ow=a['owners']; ids=tuple(map(str,a['local_ids']))
            scale=max(names)+1
            known=(gt>=0)&(ow>0)
            slots,counts=np.unique(ow[known].astype(np.int64)*scale+gt[known],return_counts=True)
            snap=defaultdict(Counter)
            for slot,n in zip(slots,counts):
                local,klass=divmod(int(slot),scale)
                name=old.names_for_slots(ids,[local])[0]
                snap[name][klass]+=int(n);total[r,name][klass]+=int(n)
            for origin,sel in [('tentative',b < -1),('blank',(b==0)|(b==-1))]:
                ok=sel & (ow>0) & (gt>=0)
                values,counts=np.unique(ow[ok].astype(np.int64)*scale+gt[ok],return_counts=True)
                for slot,n in zip(values,counts):
                    local,klass=divmod(int(slot),scale); name=old.names_for_slots(ids,[local])[0]
                    records.append((r,origin,name,klass,int(n),snap[name]))
    grades=defaultdict(Counter);conflicts=Counter()
    for r,origin,name,klass,n,snap in records:
        label=leave_capture_out(total[r,name],snap)
        grade='no_pure_other_capture_identity' if label is None else 'agree' if label==klass else 'different_or_background'
        grades[origin][grade]+=n
        if label is not None and label!=klass:
            conflicts[names[label]+' vs '+names.get(klass,'unnamed structure')]+=n
    return dict(known_new_sites_by_origin=grades,top_judged_mixed_surfaces=conflicts.most_common(8),
                note='Site diagnostic only; exclude this capture when naming the owner, include known generic structure; absence of independent ownership is unjudged.')


def grade(clip, control, base, out, report):
    receipt=old.load(out/'receipt.json');m=old.load(clip/'manifest.json')
    # Re-bind originals, not only C and results, before exposing GT to the scorer.
    order=clip_order(m)
    for key,root in [('shared_inputs',control/'shared_inputs'),('native_rasters',control/'rasters')]:
        h=hashlib.sha256();n=0
        for _,_,p in order:
            if (root/p).is_file():h.update(bytes.fromhex(old.sha(root/p)));n+=1
        if receipt['input_output'][key]!=dict(ordered_content_sha256=h.hexdigest(),identical_npz=n):
            raise ValueError('Native evidence changed: '+key)
    old.grade(clip,base,out,out/'paired-grade.json')
    doc=old.load(out/'paired-grade.json')
    doc['changed_site_judge']=audit_additions(clip,base,out/'recovery',m)
    old.save(report,doc)


def channel_raster(c, cn, b, bn, tentative):
    """Keep only one type of *new* site from an already sealed candidate.
    Never train on withheld claims. Other measurements keep the exact C ID.
    """
    slots=np.unique(-c[c < -1]-1)
    if old.names_for_slots(cn,slots)!=old.names_for_slots(bn,slots):
        raise ValueError('This offline decomposition requires the same tentative palette')
    if not old.unchanged_positives(c,cn,b,bn):raise ValueError('Different baseline populations')
    allowed=(c < -1) if tentative else ((c==-1)|(c==0))
    out=b.copy();undo=(c<=0)&(b>0)&~allowed;out[undo]=c[undo]
    return out


def channels(clip, base, arm, receipt, out, report):
    """Frozen-prediction channel attribution only; not a new selected policy."""
    from replay_local_parents import view_score
    from score_preassignment_dense import local
    r=old.load(receipt);m=old.load(clip/'manifest.json')
    if r['manifest_sha256']!=old.sha(clip/'manifest.json'):raise ValueError('Wrong clip')
    if out.exists() or '.runtime' in out.resolve().parts:raise ValueError('Choose a new scratch output')
    out.mkdir(parents=True)
    hashs=[hashlib.sha256(),hashlib.sha256()]
    for stamp,_,rel in clip_order(m):
        pp=arm/'rasters'/rel;cc=base/'rasters'/rel
        if not pp.exists() and not cc.exists():continue
        for h,p in zip(hashs,(cc,pp)):h.update(bytes.fromhex(old.sha(p)))
        with np.load(cc,allow_pickle=False) as x,np.load(pp,allow_pickle=False) as y:
            c,cn=x['owners'],tuple(map(str,x['local_ids']))
            b,bn=y['owners'],tuple(map(str,y['local_ids']))
            if int(x['stamp_ns'])!=stamp or int(y['stamp_ns'])!=stamp:raise ValueError('Raster timestamp mismatch')
            for mode in ('blank','tentative'):
                path=out/mode/'rasters'/rel;path.parent.mkdir(parents=True,exist_ok=True)
                q=channel_raster(c,cn,b,bn,mode=='tentative')
                with path.open('xb') as f:np.savez_compressed(f,owners=q,local_ids=bn,stamp_ns=stamp)
    if [h.hexdigest() for h in hashs]!=[r['input_output'][k]['ordered_content_sha256'] for k in ('rasters','output')]:
        raise ValueError('Changed frozen rasters')
    arms=dict(control=base,tentative=out/'tentative',blank=out/'blank',both=arm);v=view_score(clip,arms)
    res={}
    for key,root in arms.items():
        s=local(clip,root);a=v[key]
        res[key]=dict(clean=s['by_class']['all']['clean_owned'],furnishings=s['by_class'].get('furnishings',{}).get('clean_owned'),
            changed_view=a['transitions'].get('changed_view',{}),neighbors=s['all_furnishing_image_neighbors']['global_views'],
            lost=[item for item in a['changed_view_transitions_differing_from_control'] if item['was']=='same_clean_id'],
            new_false_joins=[item for item in a['new_or_repaired_neighbor_joins'] if item['now']=='same_dominant_owner'])
    old.save(report,dict(cohort=r['cohort'],receipt_sha256=old.sha(receipt),predictor_sha256=r['predictor_sha256'],
        note='Post-prediction attribution of sealed memberships to originally blank vs tentative sites. No retraining or new live policy; coverage metrics need not add.',scores=res))


def combine(scores,out):
    rows=[old.load(p) for p in scores];seals={v['receipt']['predictor_sha256'] for v in rows}
    if len(seals)!=1:raise ValueError('Different predictor versions')
    by={v['receipt']['cohort']:v for v in rows}
    if len(by)!=len(rows): raise ValueError('Duplicate cohort')
    guard={}
    for k,row in by.items():
        a=row['score']['control'];b=row['score']['recovery']
        added=sum(e['now']=='same_dominant_owner' for e in b['blind_new_or_fixed_neighbor_joins'])
        lost=len(b['losses_of_previously_stable'])
        delta=b['clean']['all']['clean_owned']-a['clean']['all']['clean_owned']
        guard[k]=dict(net_clean_object_observations=delta,
            net_stable_changed_views=b['changed_view'].get('same_clean_id',0)-a['changed_view'].get('same_clean_id',0),
            new_false_neighbor_joins=added,lost_previously_stable_changed_views=lost,
            regression_guard_passed=added==0 and lost==0 and delta>=0)
    old.save(out,dict(schema=1,scope='Local only. control=frozen C; recovery=C plus revisable native membership; native source and cross-rover payloads are read only.',
        guard_scope='Tested cohorts only: zero newly shared dominant neighbors, zero loss of an already stable viewpoint pair, no net clean coverage loss. Not a real-time or universal deployment guarantee.',regression_guards=guard,routes=by))


def combine_channels(scores,out):
    rows=[old.load(p) for p in scores];seals={v['predictor_sha256'] for v in rows}
    if len(seals)!=1 or len(rows)!=len({v['cohort'] for v in rows}):raise ValueError('Different policies or duplicate cohorts')
    slim={}
    for r in rows:
        def compact(s):
            v=s['changed_view'];n=s['neighbors']
            return dict(clean=s['clean'],stable=v.get('same_clean_id',0),switched=v.get('different_clean_id',0),view_pairs=v.get('total',0),
                        clean_neighbors=n['clean_separate'],neighbor_pairs=n['pair_views'],
                        newly_false_neighbors=len(s['new_false_joins']),lost_stable=len(s['lost']))
        slim[r['cohort']]=dict(prediction_receipt_sha256=r['receipt_sha256'],
            scores={k:compact(v) for k,v in r['scores'].items()})
    old.save(out,dict(predictor_sha256=seals.pop(),method='Channel attribution of the same frozen policy. Not independent models; denominators fixed within each route.',routes=slim))


def verify_repeat(first,repeat,out):
    a,b=old.load(first),old.load(repeat)
    if any(a[k]!=b[k] for k in ('cohort','predictor_sha256','baseline_predictor_sha256','native_record_sha256',
                                 'input_output','newly_positive_sites','captures','mapped','diagnostic_sums')):
        raise ValueError('Inputs, predictions, or estimator state changed')
    old.save(out,dict(cohort=a['cohort'],captures=a['captures'],predictor_sha256=a['predictor_sha256'],
        byte_identical_output=a['input_output']['output'],reference_receipt_sha256=old.sha(first),
        repeat_receipt_sha256=old.sha(repeat),opencv_workers=b['opencv_workers'],kernel_ms=b['kernel_ms'],
        scope=b['timing_scope']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='action',required=True)
    for name,args in [('predict','clip native control base reference cohort experiment out'),('grade','clip control base out report'),
                      ('channels','clip base arm receipt out report')]:
        sp=sub.add_parser(name)
        for arg in args.split():sp.add_argument(arg,type=str if arg in ('cohort','experiment') else Path)
        if name=='predict':
            sp.add_argument('--single-worker',action='store_true',help='Use one OpenCV worker in both estimator arms')
            sp.add_argument('--competing-names',action='store_true',help='Arbitrate proposed name extensions across measured occluders')
    for name in ('combine','combine-channels'):
        sp=sub.add_parser(name);sp.add_argument('scores',type=Path,nargs='+');sp.add_argument('out',type=Path)
    sp=sub.add_parser('verify-repeat')
    for n in ('first','repeat','out'):sp.add_argument(n,type=Path)
    kwargs=vars(p.parse_args());{'predict':predict,'grade':grade,'combine':combine,'channels':channels,
        'combine-channels':combine_channels,'verify-repeat':verify_repeat}[kwargs.pop('action')](**kwargs)

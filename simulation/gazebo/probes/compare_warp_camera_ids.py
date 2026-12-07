"""Alternate-frame, native-seeded camera ID holdout, evaluated after prediction.

python simulation/gazebo/probes/compare_warp_camera_ids.py CLIP NATIVE_RASTER_DIR --out /tmp/NEW.json

Even frames are unchanged measured anchors; odd frames compare native, copied
and once-warped prior IDs. A fourth, exploratory arm keeps all current decisions
and uses the warp only on untouched (raw zero) pixels. This is a camera-raster counterfactual, NOT a half-rate
SLAM rerun, identity-repair algorithm, or cross-rover decision. The next native
anchor is recomputed by the original full-rate mapper; it is not independent
ground truth. Its association to a *physical object* is scored using separate
Gazebo GT. Unknown, tentative, supplemental bitplanes and global IDs not claimed.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

SIM=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SIM.parents[1]/'crossmaps_dino_experimental'))
from collab_frame_warp import warp_labels
from crossmaps_v2_node import maximum_weight_assignment

ARMS=('native','hold','depth_warp','native_plus_untouched')


def fill_untouched(native, raw, prior):
    """Do not overwrite a measured, tentatively owned, or explicitly unassigned pixel."""
    if np.shape(native)!=np.shape(raw) or np.shape(raw)!=np.shape(prior):
        raise ValueError('Grid mismatch')
    return np.where((raw==0)&(native==0),prior,native)


def decode(owners, local_ids, table):
    """Translate positive per-view palette indices to stable, source-local IDs."""
    raw=np.asarray(owners)
    if raw.ndim!=2 or raw.dtype.kind not in 'iu':
        raise ValueError('Expected integer owner raster')
    vals, inv=np.unique(raw,return_inverse=True)
    ids=np.asarray(local_ids)
    if ids.ndim!=1: raise ValueError('Bad palette')
    lut=np.zeros(len(vals),np.int32)
    for i,v in enumerate(vals):
        if v<=0: continue
        if len(ids) and v>len(ids): raise ValueError('Owner outside palette')
        name=str(ids[v-1]) if len(ids) else str(v)
        if not name: raise ValueError('Empty owner ID')
        lut[i]=table.setdefault(name,len(table)+1)
    return lut[inv].reshape(raw.shape)


def assess(pred,gt,pot_ids):
    """One-to-one maximum summed IoU, plus independent majority for ID stability."""
    k=gt>=0
    if pred.shape!=gt.shape: raise ValueError('Prediction and truth grid mismatch')
    if not np.any(k): return {},Counter()
    counts=np.bincount(gt[k].astype(int))
    vis=[int(n) for n in np.flatnonzero(counts>=12) if n>0]
    own,roi=np.unique(pred[k],return_inverse=True)
    hist=np.bincount(gt[k].astype(np.int64)*len(own)+roi.ravel(),
                     minlength=len(counts)*len(own)).reshape(len(counts),len(own))
    # Generic structure is not an instance but predicted object pixels on it count as FP.
    h=hist[np.ix_(vis,own>0)]; keys=own[own>0]
    allids=hist[:,own>0].sum(axis=0)
    union=counts[vis,None]+allids[None,:]-h
    iou=np.divide(h,union,out=np.zeros(h.shape,dtype=float),where=union>0)
    winners={i:j for i,j in maximum_weight_assignment(iou)}
    info={}
    for i,n in enumerate(vis):
        row=h[i]; claimed=int(row.sum()); owner=0
        if claimed:
            j=int(np.argmax(row)); top=int(row[j])
            if top>=max(6,.2*counts[n],.6*claimed): owner=int(keys[j])
        info[n]=dict(n=int(counts[n]),assigned=claimed,owner=owner,
                     iou=float(iou[i,winners[i]]) if i in winners else 0.)
    pv=[vis.index(x) for x in sorted(pot_ids) if x in vis]
    pair_seen=pair_both=pair_same=0
    for i in range(len(pv)):
        for j in range(i):
            pair_seen+=1; a=info[vis[pv[i]]]['owner']; b=info[vis[pv[j]]]['owner']
            if a and b: pair_both+=1; pair_same+=int(a==b)
    pot_hist=h[pv,:]
    # A local owner with material (>=6 grid-pixel) support on two true pots.
    mixed=(pot_hist>=6).sum(axis=0)>=2
    contamin=int((pot_hist[:,mixed].sum(axis=0)-pot_hist[:,mixed].max(axis=0)).sum()) if mixed.any() else 0
    return info,Counter(known_pixels=int(k.sum()),unassigned_known_pixels=int(((pred<=0)&k).sum()),
                        true_pot_pixels=int(counts[[vis[i] for i in pv]].sum()),
                        visible_pot_pairs=pair_seen,both_dominant_pot_pairs=pair_both,same_dominant_pot_pairs=pair_same,
                        mixed_pot_owners=int(mixed.sum()),minority_pot_pixels_under_mixed_owner=contamin)


def compare_owners(a,b):
    out={}
    for k in a.keys() & b.keys():
        p,q=a[k]['owner'],b[k]['owner']
        out[k]=Counter(opportunities=1,both=int(bool(p and q)),same=int(bool(p and p==q)),
                       switches=int(bool(p and q and p!=q)),missing_from=int(not p),missing_to=int(not q))
    return out


def snapshot_tallies(info):
    return {k:Counter(visible_frames=1,gt_pixels=v['n'],assigned_pixels=v['assigned'],
                      with_dominant=int(bool(v['owner'])),sum_IoU=v['iou'],
                      matched_IoU50=int(v['iou']>=.5)) for k,v in info.items()}


def summarize(stats):
    out=dict(stats)
    for name,num,den in [('mean_one_to_one_IoU','sum_IoU','visible_frames'),('IoU50_recall','matched_IoU50','visible_frames'),
                         ('pixel_coverage','assigned_pixels','gt_pixels'),('dominant_coverage','with_dominant','visible_frames'),
                         ('stability_including_missing','same','opportunities'),('conditional_switch_rate','switches','both')]:
        if den in out: out[name]=out.get(num,0)/out[den] if out[den] else None
    return out


def score(clip,native):
    clip,native=Path(clip),Path(native)
    m=json.loads((clip/'manifest.json').read_text())
    names={int(k):v for k,v in m['evaluation']['instances'].items()}
    s=m['evaluation']['stride']
    if s!=4: raise ValueError('Expected stride=4 with source camera rasters sampled at ::4')
    pots={k for k,v in names.items() if v.startswith('tile_atrium/terracotta_')}
    tallies=defaultdict(Counter);diagnostics=defaultdict(Counter);counts=Counter()
    # Fingerprint arrays common to all arms. Avoid including wall-time timings
    # in the prediction fingerprint, or trusting a directory name as provenance.
    digests={k:hashlib.sha256() for k in ('inputs','evaluation','native')}
    def tally(arm,metric,items):
        for i,c in items.items():
            groups=['all','architecture' if names[i].startswith('architecture/') else 'furnishings']
            if i in pots or names[i].startswith(('tile_atrium/','architecture/floor/')): groups.append(names[i])
            for g in groups:tallies[(arm,metric,g)].update(c)
    for r,rows in sorted(m['robots'].items()):
        prev=None; previous_info={}; palette={}
        for ix,row in enumerate(rows):
            rel=row['path'].encode()
            for kind,path in [('inputs',clip/row['path']),('evaluation',clip/'evaluation'/row['path'])]:
                digests[kind].update(rel+b'\0'+hashlib.sha256(path.read_bytes()).digest())
            with np.load(clip/row['path'],allow_pickle=False) as f:
                full_depth=f['depth']; full_shape=full_depth.shape
                depth=full_depth[::s,::s]; K=f['K'].astype(float); K[:2,:]/=s
                T=f['T_local_camera']; stamp=int(f['stamp_ns'])
            if stamp!=row['stamp_ns'] or (prev and stamp<=prev[1]): raise ValueError('Bad capture order')
            # Missing rmap is not a blank mask: fail instead of silently evaluating a partial run.
            with np.load(native/r/f'{stamp}.npz',allow_pickle=False) as a:
                if int(a['stamp_ns'])!=stamp or not np.allclose(a['K'][:2]/s,K[:2]):
                    raise ValueError('Mismatched native projection')
                raw=a['owners']
                if tuple(a['shape'])!=full_shape or not np.allclose(a['T_local_camera'],T,atol=1e-4):
                    raise ValueError('Mismatched native pose or shape')
                digests['native'].update(rel+b'\0'+hashlib.sha256(raw.tobytes()+a['local_ids'].tobytes()).digest())
                observed=decode(raw,a['local_ids'],palette)
            if observed.shape!=depth.shape:raise ValueError('Native camera grid mismatch')
            odd=bool(ix%2)
            if odd:
                anch,_,pz,pK,pT=prev
                warped=warp_labels(anch,pz,pK,pT,depth,K,T)
                arms=dict(native=observed,hold=anch,depth_warp=warped,
                          native_plus_untouched=fill_untouched(observed,raw,warped))
            else: arms=dict.fromkeys(ARMS,observed)
            # Never read oracle labels before predicting the arms.
            with np.load(clip/'evaluation'/row['path'],allow_pickle=False) as a:
                gt=a['labels']
            if gt.shape!=depth.shape: raise ValueError('Oracle camera grid mismatch')
            counts['odd_frames' if odd else 'native_anchors']+=1
            for arm,pred in arms.items():
                info,diag=assess(pred,gt,pots)
                if odd:
                    diagnostics[arm].update(diag)
                    tally(arm,'odd_spatial',snapshot_tallies(info))
                if ix:
                    transitions=compare_owners(previous_info[arm],info)
                    tally(arm,'all_transitions',transitions)
                    tally(arm,'native_anchor_to_odd' if odd else 'odd_to_next_native_anchor',transitions)
                previous_info[arm]=info
            prev=(observed,stamp,depth,K,T)
    return dict(schema=2,clip=clip.name,manifest_sha256=hashlib.sha256((clip/'manifest.json').read_bytes()).hexdigest(),
                data_sha256={k:v.hexdigest() for k,v in digests.items()},counts=counts,arms={
        arm:dict(odd_diagnostics=dict(diagnostics[arm]),**{
            metric:{g:summarize(v) for (a,kind,g),v in tallies.items() if a==arm and kind==metric}
            for metric in ('odd_spatial','all_transitions','native_anchor_to_odd','odd_to_next_native_anchor')}) for arm in ARMS},
        policy=dict(visibility_min_pixels=12,confidence='Positive native owners only; negative/tentative or unassigned abstain. Same numeric ID on different rovers never compared.',
                    native_plus_untouched='Exploratory one-step display-only fill on raw zero pixels. Preserve raw -1, tentative and current measured IDs; never seed the next warp with fill.',
                    dominance='>=6 pixels, >=20% of target area, >=60% of its claimed pixels. Void ignored. Generic fixed structure is not a target, but claiming it penalizes IoU.',
                    iou='Maximum summed one-to-one assignment per raster, unmatched target IoU=0. GT instance-frame mean, not micro pixel IoU.',
                    limitations='Native camera owner raster only, not supplementary per-mask bitplanes nor shared IDs. Even anchor native mapper had seen intervening frames. Pure display holdout, not half-rate mapper throughput or evidence.'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip',type=Path);p.add_argument('native',type=Path);p.add_argument('--out',required=True,type=Path)
    args=p.parse_args()
    if '.runtime' in args.out.resolve().parts: p.error('Choose a new scratch path outside recordings')
    data=score(args.clip,args.native)
    with args.out.open('x') as out: json.dump(data,out,allow_nan=False,sort_keys=True)
    for arm,result in data['arms'].items():
        print(arm,result['odd_spatial']['furnishings'],result['odd_to_next_native_anchor']['furnishings'])

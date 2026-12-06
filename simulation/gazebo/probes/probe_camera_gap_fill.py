"""Frozen display experiment only: bridge short RGB-D gaps between SAME-ID samples.

Distances, boundaries and all seed/veto pixels come from this capture only;
Gazebo instance labels and benchmark names enter only after the pixels are decided.
Does not write a recording, a graph, or dashboard settings.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from score_recorded_shared_ids import APP,terminal_snapshot
from collab_shared_projection import projection_step,_label_styles,projection_from_keyframe,shared_bgr
from score_entities import uid
from object_truth import ObjectTruth


def bracketing(seed, blocked, bgr, depth, radius=10, min_axes=1):
    """Only interpolate a straight run between two measured samples; never extrapolate.

    Other positive identities, tentative/unowned evidence and calibrational
    depth or color boundaries cannot be crossed. No filled pixel can seed the
    next fill. Where competing interpolations meet, leave the raster empty.
    """
    if not 1<=min_axes<=4 or not 1<=radius<=24:raise ValueError('Invalid bounded interpolation policy')
    seed=np.asarray(seed,np.int32);blocked=np.asarray(blocked,bool)
    valid=np.isfinite(depth)&(depth>0); z=np.where(valid,depth,0).astype(np.float32)
    kernel=np.ones((3,3),np.uint8); lab=cv2.cvtColor(bgr,cv2.COLOR_BGR2LAB)
    edge=(~valid)|(cv2.dilate(z,kernel)-cv2.erode(z,kernel)>.024+.006*z)
    edge|=np.max(cv2.dilate(lab,kernel)-cv2.erode(lab,kernel),axis=2)>18
    out=np.zeros_like(seed);collision=np.zeros_like(blocked)
    lines=[]
    for x,y in ((1,0),(0,1),(1,1),(1,-1)):
        r=radius;h,w=2*r*abs(y)+1,2*r*abs(x)+1
        full=np.zeros((h,w),np.uint8);fwd=full.copy();rev=full.copy()
        for t in range(-r,r+1):
            iy,ix=h//2+t*y,w//2+t*x;full[iy,ix]=1
            if t>=0:fwd[iy,ix]=1
            if t<=0:rev[iy,ix]=1
        lines.append((full,fwd,rev))
    for k in np.unique(seed):
        if k<=0:continue
        ys,xs=np.nonzero(seed==k);sl=np.s_[max(0,ys.min()-r):ys.max()+r+1,max(0,xs.min()-r):xs.max()+r+1]
        own=(seed[sl]==k).astype(np.uint8);stop=(edge[sl]|(blocked[sl]&~own.astype(bool))).astype(np.uint8)
        own[stop!=0]=0;keep=np.zeros_like(own)
        for full,a,b in lines:
            if not own.any():break
            keep+=cv2.dilate(own,a)&cv2.dilate(own,b)&(cv2.dilate(stop,full)==0)
        fill=(keep>=min_axes)&~blocked[sl];collision[sl]|=fill&(out[sl]!=0)&(out[sl]!=k)
        out[sl][fill]=k
    out[collision]=0
    return np.where(seed>0,seed,out)


def experiment(run,actual,pair_only=False,min_axes=1,pair_image=None):
    run=run.resolve();truthfile=(run/'probe-keyframe-truth.json').read_bytes()
    if actual['run']!=run.name or actual['frozen_truth_sha256']!=hashlib.sha256(truthfile).hexdigest():
        raise ValueError('Scoring inventory and exact frozen run must match')
    frozen=json.loads(truthfile);snap=terminal_snapshot(run,frozen)
    members={m['id']:g['id'] for g in snap['global_entities'] for m in g['members']}
    live={m:members[m] for e in snap['entity_links'] if e['state']=='accepted' and all(
          e.get(p) is True for p in ('active','alignment_valid','compatible_current')) for m in e['members']}
    codes={s:i for i,s in enumerate(sorted(set(live.values())),1)}
    # Which truth instance owns which canonical ID is for grading only. The
    # renderer below takes all confirmed candidates, including unscored ones.
    graded={n:set(codes[g] for g in o['canonical_ids']) for n,o in actual['objects'].items()
            if o['role']=='furnishing' and o['canonical_ids']}
    judge=ObjectTruth.from_sdf(run/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+run.name)/'evidence'
    illustration=actual.get('paired_render',{})
    focus=set(illustration.get('frames',[]))
    if (pair_only or pair_image) and len(focus)!=2:raise ValueError('No scored reference camera pair in this report')
    image_rows={}
    totals={s:defaultdict(Counter) for s in ('before','after')};pair_results={};elapsed=[]
    for fid,fr in sorted(frozen['frames'].items()):
        if pair_only and fid not in focus:continue
        with np.load(folder/('frame-'+fid+'.npz'),allow_pickle=False) as z:
            if 'camera_ownership' in z.files:
                raise ValueError('This gap experiment applies to legacy sparse captures only, not archived ownership rasters')
            f=json.loads(str(z['metadata'].item()))
            if (f['id'],f['robot_id'],f['stamp_ns'])!=(fid,fr['robot'],fr['stamp_ns']):raise ValueError('Wrong capture')
            for k in ('rgb','depth','K','T_local_camera','T_camera_base'):
                if k in z:f[k]=z[k]
            for j,s in enumerate(f['surfaces']):s['points_camera']=z[f's{j}_points_camera']
        step=projection_step(f['depth'].shape)
        depth=f['depth'][::step,::step];p=projection_from_keyframe(f,0.)
        table={str(s['entity_id']):live[u] for s in f['surfaces'] if s['entity_id'] is not None
               and (u:=uid('entity',f['robot_id'],f['session_id'],str(s['entity_id']))) in live}
        if p is not None:
            _,idx,_,styles=_label_styles(p,table);blocked=p.owners!=0
            if p.mask_owners is not None:blocked|=p.mask_owners!=0
            base=np.array([codes.get(s[2],0) if s else 0 for s in styles],np.int32)[idx]
            frozen_codes={codes[g] for k,g in table.items() if k.startswith(('floor:','wall:'))}
            fixed=np.isin(base,list(frozen_codes));start=time.perf_counter()
            filled=bracketing(np.where(fixed,0,base),blocked,p.bgr,depth,min_axes=min_axes)
            filled[fixed]=base[fixed];elapsed.append(time.perf_counter()-start)
        else:base=filled=np.zeros_like(depth,np.int32)
        if pair_image and fid in focus:
            palette=np.zeros((len(codes)+1,3),np.uint8)
            for g,i in codes.items():palette[i]=shared_bgr(g)
            raw=f['rgb'][::step,::step];imgs=[]
            for title,paint in (('Measured samples',base),('Measured + same-frame gap preview (not new evidence)',filled)):
                preview=raw.copy();s=paint>0
                preview[s]=(.28*raw[s]+.72*palette[paint[s]]).astype(np.uint8)
                bar=np.full((32,preview.shape[1],3),24,np.uint8)
                cv2.putText(bar,title+' / '+fr['robot'],(7,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),1,cv2.LINE_AA)
                imgs.append(np.vstack((bar,preview)))
            image_rows[fr['robot']]=np.hstack(imgs)
        # The independent judge is consulted only after the masks are final.
        true=judge.label(f['depth'],f['K'],np.asarray(fr['T_world_camera']),stride=4*step);known=true>=0
        nameidx={n:i for i,n in judge.instances.items()};on_pair={}
        for name,cs in graded.items():
            gt=true==nameidx[name]
            for mode,paint in (('before',base),('after',filled)):
                mask=np.isin(paint[::4,::4],list(cs));tp=int((mask&gt).sum());fp=int((mask&known&~gt).sum())
                stats=Counter(tp=tp,fp=fp,unknown=int((mask&~known).sum()),gt=int(gt.sum()))
                for k in range(3):
                    n='tile_atrium/terracotta_'+str(k)
                    if n!=name:stats['on_pot_'+str(k)]=int((mask&(true==nameidx[n])).sum())
                totals[mode][name].update(stats)
                if fid in focus and name in illustration.get('names',[]):on_pair.setdefault(name,{})[mode]=dict(stats)
        if fid in focus:pair_results[fr['robot']]=dict(frame=fid,objects=on_pair)
    def metric(c):
        c=Counter(c);return dict(**c,iou=round(c['tp']/max(1,c['gt']+c['fp']),5),
                                precision=round(c['tp']/max(1,c['tp']+c['fp']),5))
    for info in pair_results.values():
        for name,val in info['objects'].items():info['objects'][name]={k:metric(v) for k,v in val.items()}
    if pair_image:
        if len(image_rows)!=2:raise ValueError('Both exact reference captures are required')
        ok,data=cv2.imencode('.jpg',np.vstack([image_rows[r] for r in sorted(image_rows)]),[cv2.IMWRITE_JPEG_QUALITY,89])
        if not ok:raise ValueError('Cannot encode comparison image')
        with pair_image.open('xb') as w:w.write(data.tobytes())
    return dict(run=run.name,cohort=('paired captures' if pair_only else 'all retained captures'),captures=2 if pair_only else len(frozen['frames']),
                policy='across <=20px gaps bracketed by exact same confirmed sampled identity; registered RGB/depth smoothness, no competing source ownership; no cascading; explicit local structural seeds left unchanged',
                min_bracketing_axes=min_axes,elapsed_p50_ms=round(1000*np.median(elapsed),2) if elapsed else None,
                micro={k:metric(sum(v.values(),Counter())) for k,v in totals.items()},
                by_name={n:{k:metric(v[n]) for k,v in totals.items()} for n in sorted(graded)},pair=pair_results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('actual',type=Path)
    p.add_argument('--pair-only',action='store_true');p.add_argument('--axes',choices=(1,2),type=int,default=1)
    p.add_argument('--pair-image',type=Path,help='Offline measured versus interpolated preview of the same two frozen captures')
    p.add_argument('--output',type=Path,required=True);args=p.parse_args()
    if args.output.exists() or args.pair_image and args.pair_image.exists():raise SystemExit('Output exists')
    result=experiment(args.run,json.loads(args.actual.read_bytes()),args.pair_only,args.axes,args.pair_image)
    with args.output.open('x') as w:json.dump(result,w,indent=2);w.write('\n')
    print(json.dumps({k:result[k] for k in ('captures','elapsed_p50_ms','micro')}))

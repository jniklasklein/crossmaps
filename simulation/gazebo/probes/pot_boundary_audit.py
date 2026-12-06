"""Diagnose and replay local part enclosure using source RGB-D evidence only.

Each additional mask is generated from image colour/depth discontinuities;
the two putative children are never positive prompts for a common mask.
Decide every nearby source-pair before using Gazebo to grade candidates.
"""
import argparse
from collections import Counter, defaultdict
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

from replay_part_links import load_inputs
from score_local_segmentation import replay_sources
from replay_dense_enclosures import view_evidence, visible_pixels
from replay_dense_observations import predict, STRIDE
from score_local_enclosures import view_status, assess
from score_entities import surface_votes, classify, BACKGROUND
from object_truth import ObjectTruth
from collab_contact_regions import candidates
from collab_occluded_parts import occluder_evidence, occlusion_pass


def contact_masks(bgr,depth):
    h,w=depth.shape
    step=max(2,int(np.ceil(max(w/320,h/192))))
    lattice=depth[::step,::step]
    # Each lattice sample is centered on an actual integer source pixel,
    # not at the center of a block or resize bin. Never extend an outline
    # over a color/depth discontinuity into the neighbor.
    yy,xx=np.mgrid[:h:STRIDE,:w:STRIDE]
    y=np.minimum(np.rint(yy/step).astype(int),lattice.shape[0]-1)
    x=np.minimum(np.rint(xx/step).astype(int),lattice.shape[1]-1)
    z=depth[yy,xx];other=lattice[y,x]
    valid=(np.abs(z-other)<.03+.012*other)&(np.max(cv2.absdiff(bgr[yy,xx],bgr[y*step,x*step]),axis=-1)<35)
    rows=[]
    for indices in candidates(bgr,depth,step):
        m=np.zeros(lattice.shape,dtype=bool)
        m.flat[indices]=True
        rows.append(m[y,x]&valid)
    return np.asarray(rows,dtype=bool).reshape((-1,*yy.shape))


def source_window(run,robot,seq,window_s):
    b,frames,_=load_inputs(run)
    seed,=[f for f in frames if f['robot_id']==robot and f['seq']==seq]
    fs=sorted([f for f in frames if f['source_id']==seed['source_id']],key=lambda f:f['stamp_ns'])
    earlier=[f for f in fs if f['stamp_ns']<=seed['stamp_ns']]
    seed=replay_sources(earlier,{'boundaries','compact'})[-1]
    series=[f for f in fs if 0<=f['stamp_ns']-seed['stamp_ns']<=window_s*1e9]
    buckets=defaultdict(list)
    for s in seed['surfaces']:
        if s['entity_id'] is not None:buckets[s['entity_id']].append(s['points_camera'])
    points={k:np.vstack(chunks) for k,chunks in buckets.items()}
    pose=seed['T_local_camera']
    cloud={k:v@pose[:3,:3].T+pose[:3,3] for k,v in points.items() if len(v)>=8}
    pairs=[]
    for a,bid in combinations(sorted(cloud),2):
        if not any(k.startswith('mask:part:') for k in (a,bid)):continue
        x,y=cloud[a],cloud[bid]
        if np.linalg.norm(np.maximum(0,np.maximum(x.min(0),y.min(0))-np.minimum(x.max(0),y.max(0))))<=.075:
            pairs.append((a,bid))
    return b,seed,series,points,cloud,pairs


def mask_stats(bank,px,areas,target,valid):
    if not len(bank):return []
    sizes=bank.sum((1,2))
    cvg=np.stack([bank[:,q[:,1],q[:,0]].mean(1) for q in px],axis=1)
    ious=(bank&target).sum((1,2))/np.maximum(1,((bank&valid)|target).sum((1,2)))
    tight=(sizes<=1.65*sum(areas))&(sizes>=.35*max(areas))&(sizes<=12*min(areas))
    rows=[]
    for criterion,choices in [('best_annotated_iou',np.argsort(-ious)),('best_tight_bilateral',np.argsort(-cvg.min(1)))]:
        i=next((int(i) for i in choices if criterion=='best_annotated_iou' or tight[i]),None)
        if i is None:continue
        rows.append(dict(pick=criterion,index=i,projected_coverage=np.round(cvg[i],3).tolist(),area=int(sizes[i]),
                         area_over_child_areas=round(float(sizes[i]/sum(areas)),3),iou=round(float(ious[i]),3),
                         passes=bool(tight[i] and min(cvg[i])>=.78)))
    return rows


def audit(run,robot,seq,window_s,focus,truth_name,sam=False):
    b,seed,frames,points,cloud,pairs=source_window(run,robot,seq,window_s)
    if focus and tuple(sorted(focus)) not in pairs:raise ValueError('Focus children not both in seed candidates')
    model=None
    if sam:
        import torch
        from segment_coverage import Segmenter
        torch.set_num_threads(2)
        params=json.loads((run/'coordinator-config.json').read_text())['perception']['parameters']
        model=Segmenter(params)
    arms={k:defaultdict(list) for k in ('baseline','with_contact','occlusion')}
    occtable=defaultdict(list)
    details=[]
    for f in frames:
        base=predict(f['rgb'],f['depth'])[0]
        if model:
            masks,_=model.predict(cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB))
            if len(masks):base=np.concatenate((base,np.array(masks)[:,::STRIDE,::STRIDE]))
        extra=contact_masks(f['rgb'],f['depth'])
        args=(f['T_local_camera'],f['K'],f['depth'][::STRIDE,::STRIDE])
        for arm,bank in [('baseline',base),('with_contact',np.concatenate((base,extra)))]:
            sizes=bank.sum((1,2))
            view=(*args,bank,sizes); vis={k:view_evidence(v,view) for k,v in cloud.items()}
            for a,bid in pairs:arms[arm][a,bid].append((f,view_status(vis[a],vis[bid],sizes)))
        lab=cv2.cvtColor(np.ascontiguousarray(f['rgb'][::STRIDE,::STRIDE]),cv2.COLOR_BGR2LAB)
        projected={k:visible_pixels(v,*args) for k,v in cloud.items()}
        for a,bid in pairs:
            stats=occluder_evidence(projected[a],projected[bid],lab,args[2])
            occtable[a,bid].append(stats)
            status=arms['with_contact'][a,bid][-1][1]
            if occlusion_pass(stats):status='joint'
            arms['occlusion'][a,bid].append((f,status))
        if focus:
            px=[visible_pixels(cloud[k],*args) for k in focus]
            details.append((f,px,base,extra))
    decisions={arm:{p:assess(v,b._distinct_views) for p,v in pairscores.items()} for arm,pairscores in arms.items()}
    truth=json.loads((run/'probe-keyframe-truth.json').read_bytes())['frames']
    scene=ObjectTruth.from_sdf(run/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    def labels(f):
        return scene.label(f['depth'],f['K'],truth[f['id']]['T_world_camera'],stride=STRIDE)
    seedtruth=labels(seed)
    names={k:classify(surface_votes(p,seed['depth'],seed['K'],seedtruth,scene.instances,STRIDE),len(p))[0] for k,p in points.items()}
    results={}
    for arm,states in decisions.items():
        counts=Counter();hard=Counter();rows=[]
        for pair,accepted in states.items():
            x,y=[names[k] for k in pair]
            outcome=('unscored' if x in (None,BACKGROUND) or y in (None,BACKGROUND)
                     else 'same' if x==y else 'different')
            counts['tested_'+outcome]+=1
            if accepted:counts['parent_'+outcome]+=1
            neighbor=(outcome=='different' and all('terracotta_' in n or 'potting_crate' in n for n in (x,y)))
            if neighbor:hard['tested']+=1;hard['accepted']+=int(accepted)
            if accepted or neighbor or (focus and set(pair)==set(focus)):
                row=dict(parts=pair,labels=[x,y],parent=accepted,views={f['seq']:s for f,s in arms[arm][pair]})
                if arm=='occlusion':
                    row['occluder']={f['seq']:stats for f,stats in zip(frames,occtable[pair])}
                rows.append(row)
        results[arm]=dict(counts=counts,pot_crate_controls=hard,rows=rows)
    diagnostic=[];panels=[]
    for f,px,base,extra in details:
        gt=labels(f);target=gt==next(k for k,n in scene.instances.items() if n==truth_name)
        if not target.any() or any(q is None for q in px):
            diagnostic.append(dict(seq=f['seq'],reason='target_or_child_not_visible'));continue
        areas=[max(len(q),cv2.contourArea(cv2.convexHull(q.astype(np.int32)))) for q in px]
        stats={k:mask_stats(v,px,areas,target,gt>=0) for k,v in [('baseline',base),('contact',extra),('truth',target[None])]}
        # After decisions only: identify what the Gazebo depth judge actually
        # rendered between the parts. This is NOT a proposed filled mask.
        hulls=[cv2.fillConvexPoly(np.zeros_like(target,dtype=np.uint8),
               cv2.convexHull(q.astype(np.int32)),1).astype(bool) for q in [*px,np.vstack(px)]]
        gap=gt[hulls[2]&~(hulls[0]|hulls[1])]
        occluding_labels={scene.instances.get(int(k),'void' if k<0 else 'background'):int(n)
                          for k,n in zip(*np.unique(gap,return_counts=True))}
        diagnostic.append(dict(seq=f['seq'],samples=[len(q) for q in px],child_areas=areas,
                               between_child_hulls_truth=occluding_labels,masks=stats))
        panes=[]
        yy,xx=np.where(target)
        x0,x1=max(0,xx.min()-4),min(target.shape[1],xx.max()+6)
        y0,y1=max(0,yy.min()-4),min(target.shape[0],yy.max()+6)
        for src,bank in [('baseline',base),('contact',extra),('truth',target[None])]:
            # Exact source coordinates, repeated only for legibility in the thumbnail.
            m=bank[stats[src][0]['index']] if stats[src] else np.zeros_like(target)
            crop=cv2.resize(f['rgb'][y0*STRIDE:y1*STRIDE,x0*STRIDE:x1*STRIDE],(170,130))
            select=lambda a:cv2.resize(a[y0:y1,x0:x1].astype('u1'),(170,130),interpolation=cv2.INTER_NEAREST)
            contours,_=cv2.findContours(select(m),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(crop,contours,-1,(25,250,25),1)
            for q,c in zip(px,[(245,200,10),(140,30,255)]):
                for x,y in q:
                    if x0<=x<x1 and y0<=y<y1:
                        cv2.circle(crop,(int((x-x0+.5)*170/(x1-x0)),int((y-y0+.5)*130/(y1-y0))),2,c,-1)
            bar=np.full((22,170,3),20,np.uint8)
            cv2.putText(bar,f"{f['seq']} {src}",(4,17),cv2.FONT_HERSHEY_SIMPLEX,.46,(245,245,245),1,cv2.LINE_AA)
            panes.append(np.vstack((bar,crop)))
        panels.append(np.hstack(panes))
    return dict(run=run.name,robot=robot,seed=seq,captures=[f['seq'] for f in frames],pairs=len(pairs),
                esam=sam,results=results,diagnostic=diagnostic),np.vstack(panels) if panels else None


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path);p.add_argument('--robot',default='rover_b')
    p.add_argument('--seed',type=int,default=502);p.add_argument('--seconds',type=float,default=45.)
    p.add_argument('--focus',nargs=2,help='Plot these existing child IDs; never alters candidate set')
    p.add_argument('--truth-name',help='For post-decision diagnostic only')
    p.add_argument('--sam',action='store_true');p.add_argument('--image',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.focus and not a.truth_name:p.error('Specify oracle object for diagnostic')
    for dest in (a.output,a.image):
        if dest and (dest.exists() or '.runtime' in dest.resolve().parts):p.error('Use new paths outside recordings')
    report,img=audit(a.run.resolve(),a.robot,a.seed,a.seconds,a.focus,a.truth_name,a.sam)
    if a.output:
        with a.output.open('x') as f:json.dump(report,f,indent=2,allow_nan=False);f.write('\n')
    else:print(json.dumps(report,indent=2,allow_nan=False))
    if a.image and img is not None:
        ok,data=cv2.imencode('.jpg',img,[int(cv2.IMWRITE_JPEG_QUALITY),90])
        if not ok:raise ValueError('Failed to encode visual')
        with a.image.open('xb') as f:f.write(data)

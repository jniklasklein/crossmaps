"""Can a local parent explain two source IDs without changing either child?

Freeze one capture's measured child patches, reproject into later *same-source*
RGB-D images, and decide pairwise parents before consulting Gazebo labels.
This is a diagnostic of local grouping, not a shared-ID result.
"""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path

import cv2
import numpy as np

from replay_part_links import load_inputs
from score_local_segmentation import replay_sources
from replay_dense_enclosures import view_evidence,visible_pixels
from replay_dense_observations import predict, STRIDE
from score_entities import surface_votes,classify,BACKGROUND
from object_truth import ObjectTruth


def assess(evidence,distinct):
    joint=[f for f,status in evidence if status=='joint']
    apart=sum(status=='apart' for _,status in evidence)
    return (len(joint)>=max(2,2*apart) and any(distinct(a,b) for a,b in combinations(joint,2)))


def view_status(left,right,sizes):
    if left is None or right is None:return 'not_visible'
    i,s=left;j,t=right
    if any(sizes[k]<=1.65*(s+t) for k in np.intersect1d(i,j)):return 'joint'
    return 'apart' if any(sizes[i]<1.4*s) and any(sizes[j]<1.4*t) else 'no_enclosure'


def crop_bounds(xy,w,h):
    # Shared crop lattice is deterministic and never chosen using a pair or truth.
    cw,ch=min(w,192),min(h,192)
    x,y=np.clip(np.rint((xy-[cw/2,ch/2])/64).astype(int)*64,[0,0],[w-cw,h-ch])
    return int(x),int(y),cw,ch


def point_masks(model,frame,cloud,cropped=False):
    """Each child gets one independent positive point, never a pair prompt."""
    import torch
    rgb=cv2.cvtColor(frame['rgb'],cv2.COLOR_BGR2RGB)
    h,w=rgb.shape[:2]
    prompts={}
    for k,p in cloud.items():
        xy=visible_pixels(p,frame['T_local_camera'],frame['K'],frame['depth'][::STRIDE,::STRIDE])
        if xy is not None:
            prompts[k]=xy[np.argmin(np.square(xy-np.median(xy,axis=0)).sum(1))]*STRIDE
    masks={};tiles=defaultdict(list)
    for k,point in prompts.items():
        tiles[crop_bounds(point,w,h) if cropped else (0,0,w,h)].append(k)
    with torch.inference_mode():
      for (x,y,cw,ch),keys in tiles.items():
        scale=min(1,model.params['esam_input_max_side']/max(ch,cw))
        rw,rh=round(cw*scale),round(ch*scale)
        img=torch.from_numpy(cv2.resize(rgb[y:y+ch,x:x+cw],(rw,rh)).astype(np.float32)/255).permute(2,0,1)[None]
        embedding=model.esam_model.get_image_embeddings(img)
        for start in range(0,len(keys),16):
            batch=keys[start:start+16]
            points=torch.tensor((np.asarray([prompts[k] for k in batch])-[x,y])*[rw/cw,rh/ch],dtype=torch.float32)[None,:,None,:]
            logits,scores=model.esam_model.predict_masks(embedding,points,torch.ones(points.shape[:-1],dtype=torch.long),
                                                         True,rh,rw,rh,rw)
            for j,k in enumerate(batch):
                b=scores[0,j].argmax();l=logits[0,j,b].numpy()
                offset=model.params['esam_stability_logit_offset']
                if (float(scores[0,j,b])<model.params['esam_min_iou_pred'] or
                    (l>=offset).sum()/max(1,(l>=-offset).sum())<model.params['esam_min_stability_score']):continue
                m=cv2.resize((l>=0).astype(np.uint8),(cw,ch),interpolation=cv2.INTER_NEAREST)
                if cropped and (m[0].any() or m[-1].any() or m[:,0].any() or m[:,-1].any()):continue
                if model.params['esam_min_mask_area_px']<=m.sum()<=h*w*model.params['esam_max_mask_area_frac']:
                    canvas=np.zeros((h,w),dtype=bool);canvas[y:y+ch,x:x+cw]=m
                    masks[k]=canvas[::STRIDE,::STRIDE].copy()
    return prompts,masks


def independent_joint(a,b,cloud,view,prompts,masks):
    if a not in masks or b not in masks or np.linalg.norm(prompts[a]-prompts[b])<2*STRIDE:return False
    m,n=masks[a],masks[b]
    if (m&n).sum()<.75*max(1,(m|n).sum()):return False
    bank=np.stack([m,n]);sizes=bank.sum((1,2));args=(*view[:3],bank,sizes)
    hits=[view_evidence(cloud[k],args) for k in (a,b)]
    # Both outlines must enclose both depth-supported footprints independently.
    return all(row is not None and len(row[0])==2 for row in hits) and max(sizes)<=1.65*sum(row[1] for row in hits)


def run(path,robot,seq,sam,prompted=False,cropped=False):
    backend,all_frames,_=load_inputs(path)
    frames=[f for f in all_frames if f['robot_id']==robot]
    seed,= [f for f in frames if f['seq']==seq]
    prefix=[f for f in frames if f['source_id']==seed['source_id'] and f['stamp_ns']<=seed['stamp_ns']]
    seed=replay_sources(prefix,{'boundaries','compact'})[-1]
    window=[f for f in frames if f['source_id']==seed['source_id'] and 0<=f['stamp_ns']-seed['stamp_ns']<=45e9]
    surfaces=defaultdict(list)
    for s in seed['surfaces']:
        if s['entity_id'] is not None:surfaces[s['entity_id']].append(s['points_camera'])
    pts={k:np.vstack(v) for k,v in surfaces.items()}
    t=seed['T_local_camera']; cloud={k:v@t[:3,:3].T+t[:3,3] for k,v in pts.items() if len(v)>=8}
    pairs={}
    for a,b in combinations(sorted(cloud),2):
        if not any(k.startswith('mask:part:') for k in (a,b)):continue
        x,y=cloud[a],cloud[b]
        if np.linalg.norm(np.maximum(0,np.maximum(x.min(0),y.min(0))-np.minimum(x.max(0),y.max(0))))>.075:continue
        pairs[a,b]=[]
    if sam or prompted:
        import torch
        from segment_coverage import Segmenter
        torch.set_num_threads(2)
        cfg=json.loads((path/'coordinator-config.json').read_bytes())['perception']['parameters']
        model=Segmenter({k:cfg.get(k,v) for k,v in Segmenter.defaults.items()})
    for f in window:
        masks=predict(f['rgb'],f['depth'])[0]
        if sam:
            mm,_=model.predict(cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB))
            if len(mm):masks=np.concatenate((masks,np.asarray(mm,dtype=bool)[:,::STRIDE,::STRIDE]))
        sizes=masks.sum((1,2))
        view=(f['T_local_camera'],f['K'],f['depth'][::STRIDE,::STRIDE],masks,sizes)
        hit={k:view_evidence(v,view) for k,v in cloud.items()}
        if prompted:prompts,solo=point_masks(model,f,cloud,cropped)
        for (a,b),obs in pairs.items():
            status=view_status(hit[a],hit[b],sizes)
            if prompted and status=='no_enclosure' and independent_joint(a,b,cloud,view,prompts,solo):
                status='joint'
            obs.append((f,status))
    decisions={k:assess(v,backend._distinct_views) for k,v in pairs.items()}
    truth=json.loads((path/'probe-keyframe-truth.json').read_bytes())['frames']
    scene=ObjectTruth.from_sdf(path/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    # Judge-only upper bound on the gates: could even a perfect instance mask
    # certify the known pair? Never add this mask to the prediction bank.
    diagnostic=[]; focus=('mask:part:228','mask:part:238')
    if robot=='rover_b' and path.name=='20261128-211856-88832' and all(k in cloud for k in focus):
        target=next(i for i,n in scene.instances.items() if n=='tile_atrium/terracotta_2')
        for f in window:
            label=scene.label(f['depth'],f['K'],np.asarray(truth[f['id']]['T_world_camera']),stride=STRIDE)
            mask=(label==target)[None];size=mask.sum((1,2))
            args=(f['T_local_camera'],f['K'],f['depth'][::STRIDE,::STRIDE],mask,size)
            h=[view_evidence(cloud[k],args) for k in focus]
            areas=[None if row is None else round(float(row[1]),1) for row in h]
            ratio=None if any(row is None for row in h) else round(float(size[0]/sum(row[1] for row in h)),2)
            diagnostic.append(dict(seq=f['seq'],modeled_pixels=int(size[0]),child_areas=areas,
                each_accepts_true_mask=[bool(row is not None and len(row[0])) for row in h],
                true_area_over_children=ratio,passes=bool(all(row is not None and len(row[0]) for row in h)
                    and size[0]<=1.65*sum(row[1] for row in h))))
    labels=scene.label(seed['depth'],seed['K'],np.array(truth[seed['id']]['T_world_camera']),stride=STRIDE)
    names={k:classify(surface_votes(p,seed['depth'],seed['K'],labels,scene.instances,STRIDE),len(p))[0] for k,p in pts.items()}
    rows=[];outcomes=Counter();neighbors=Counter()
    for (a,b),promoted in decisions.items():
        x,y=names[a],names[b]
        outcome='unscored' if x in (None,BACKGROUND) or y in (None,BACKGROUND) else 'same' if x==y else 'different'
        if promoted:outcomes[outcome]+=1
        control=x and y and x!=y and all('terracotta_' in n or 'potting_crate' in n for n in (x,y))
        if control:
            neighbors['tested']+=1;neighbors['promoted']+=int(promoted)
        if promoted or control or (x==y and x and 'terracotta_' in x) or (a,b)==focus:
            rows.append(dict(children=[a,b],truth=[x,y],parent=promoted,views={f['seq']:s for f,s in pairs[a,b]}))
    return dict(run=path.name,robot=robot,seed=seq,source_frames=[f['seq'] for f in window],
                candidate_pairs=len(pairs),parent_outcomes=outcomes,pot_neighbor_controls=neighbors,rows=rows,
                oracle_feasibility_only=diagnostic,esam=sam,independent_prompts=prompted,cropped=cropped)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--robot',default='rover_b');p.add_argument('--seed',type=int,default=502)
    p.add_argument('--sam',action='store_true');p.add_argument('--output',type=Path)
    p.add_argument('--prompted',action='store_true',help='Add a bilateral, part-prompted enclosure only in undecided views')
    p.add_argument('--cropped',action='store_true',help='Run the independent point prompts in 192px crops; reject clipped outlines')
    a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Use a fresh path outside recordings')
    out=json.dumps(run(a.run.resolve(),a.robot,a.seed,a.sam,a.prompted or a.cropped,a.cropped),indent=2,allow_nan=False)
    if a.output:
        with a.output.open('x') as f:f.write(out+'\n')
    else:print(out)

"""Paired offline baseline/detail-prompt replay. No ROS nodes, no map writes.

Select one retained capture per rover nearest the midpoint of each start /
meeting hold before inspecting any oracle labels. Both policies receive the
same RGB, same weights, same decoding/filter thresholds. The scorer alone
sees evaluator labels. This is mask proposal coverage, not entity recall.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys
from threading import Lock
from time import monotonic
from types import SimpleNamespace

import cv2
import numpy as np
import torch

SIM=Path(__file__).resolve().parents[1]
APP=SIM.parents[1]/'crossmaps_dino_experimental'
sys.path[:0]=[str(APP),str(SIM)]
from crossmaps_v2_node import CrossMapsNode
from collab_detail_regions import detail_regions
from efficient_sam.efficient_sam import build_efficient_sam
from object_truth import ObjectTruth


class Segmenter:
    defaults=dict(esam_prompt_grid_x=10,esam_prompt_grid_y=6,esam_min_mask_area_px=400,
                  esam_max_mask_area_frac=.75,esam_min_iou_pred=.65,esam_min_stability_score=.78,
                  esam_nms_iou=.8,esam_nms_containment=.97,esam_nms_containment_min_area_ratio=.70,
                  esam_max_masks=36,esam_stability_logit_offset=.05,esam_input_max_side=640,
                  esam_detail_prompts=0)

    def __init__(self, config):
        self.params={k:config.get(k,v) for k,v in self.defaults.items()}
        self.device='cpu'
        self.inference_lock=Lock()
        self.esam_model=build_efficient_sam(encoder_patch_embed_dim=192,encoder_num_heads=3,
                checkpoint=str(APP.parent/'weights/efficient_sam_vitt.pt')).cpu().eval()

    def get_parameter(self,k):
        return SimpleNamespace(value=self.params[k])
    _mask_iou=CrossMapsNode._mask_iou
    make_esam_grid_prompts=CrossMapsNode.make_esam_grid_prompts
    filter_esam_masks=CrossMapsNode.filter_esam_masks
    predict=CrossMapsNode.segment_esam_masks


def matched(masks,labels,stride):
    valid=labels>=0
    truth,areas=np.unique(labels[labels>0],return_counts=True)
    truth=truth[areas>=400/stride**2]
    proposals=[m[::stride,::stride]&valid for m in masks]
    pairs=[]
    for i,k in enumerate(truth):
        target=labels==k
        for j,m in enumerate(proposals):
            intersection=np.count_nonzero(m&target)
            iou=intersection/max(1,np.count_nonzero(m)+np.count_nonzero(target)-intersection)
            if iou>=.5:
                pairs.append((iou,i,j))
    left,right=set(),set()
    for _,i,j in sorted(pairs,reverse=True):
        if i not in left and j not in right:
            left.add(i);right.add(j)
    return Counter(visible=len(truth),matched=len(left),masks=len(masks))


def replay(run,evidence,robot,rgbd_budget=0):
    config=json.loads((run/'coordinator-config.json').read_text())['perception']['parameters']
    if config.get('esam_variant','vitt')!='vitt' or config.get('esam_checkpoint'):
        raise ValueError('This replay expects the default local EfficientSAM-ViTT checkpoint')
    route=json.loads((run/'route.json').read_text())
    truth=json.loads((run/'probe-keyframe-truth.json').read_text())
    if (route.get('status')!='completed' or not route['run_id']==truth['run_id']==run.name or
            json.loads((evidence/'evaluation.json').read_text()).get('run_id')!=run.name):
        raise ValueError('Require completed route and matching run provenance')
    frames=truth['frames']
    if not 0 < len(frames)<=2048 or not all(re.fullmatch('[a-f0-9]{20}',k) for k in frames):
        raise ValueError('Malformed or oversized frame index')
    scene=ObjectTruth.from_sdf(run/'world/crossmaps_lab.sdf')
    model=Segmenter(config)
    all_scores={r:{p:Counter() for p in (['detail','detail+RGBD'] if rgbd_budget else ['grid','detail'])} for r in robot}
    for window in route['windows']:
        if window['kind'] not in ['separate_start','rendezvous']:
            continue
        lo,hi=window['start_ns'],window['end_ns']
        for name in robot:
            options=[k for k,v in frames.items() if v['robot']==name and lo<=v['stamp_ns']<=hi]
            if not options:
                continue
            key=min(options,key=lambda k: (abs(frames[k]['stamp_ns']-(lo+hi)/2),k))
            with np.load(evidence/f'frame-{key}.npz',allow_pickle=False) as z:
                rgb=cv2.cvtColor(z['rgb'],cv2.COLOR_BGR2RGB)
                depth,K=z['depth'],z['K']
                meta=json.loads(str(z['metadata'].item()))
                if (meta.get('id'),meta.get('robot_id'),meta.get('stamp_ns'))!=(key,name,frames[key]['stamp_ns']):
                    raise ValueError('Frame identity mismatch')
            result={}; times={}
            proposals={}
            for policy,budget in ([('detail',12)] if rgbd_budget else [('grid',0),('detail',12)]):
                model.params['esam_detail_prompts']=budget
                start=monotonic()
                filtered,_=model.predict(rgb)
                times[policy]=round(monotonic()-start,3)
                proposals[policy]=filtered
            if rgbd_budget:
                start=monotonic()
                extra,_=detail_regions(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),depth,filtered,rgbd_budget)
                proposals['detail+RGBD']=[*filtered,*extra]
                times['RGBD_proposals_only']=round(monotonic()-start,3)
            labels=scene.label(depth,K,frames[key]['T_world_camera'],stride=4)
            for policy,masks in proposals.items():
                result[policy]=matched(masks,labels,4)
                all_scores[name][policy].update(result[policy])
            print(json.dumps(dict(phase=window['id'],rover=name,frame=key,inference_s=times,results=result)),flush=True)
    print(json.dumps(dict(totals=all_scores)),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runtime',type=Path);p.add_argument('evidence',type=Path)
    p.add_argument('--rover',choices=['rover_a','rover_b'],action='append')
    p.add_argument('--rgbd-budget',type=int,choices=range(13),default=0,help='Pair production detail eSAM vs the same masks plus bounded RGB-D proposals')
    args=p.parse_args()
    torch.set_num_threads(2);cv2.setNumThreads(1)
    replay(args.runtime,args.evidence,args.rover or ['rover_a','rover_b'],args.rgbd_budget)

"""Independent offline evaluation of sensor-only dense region proposals.

Scored proposals are *not* object identities. Report class-agnostic one-to-one
mask recall at IoU .50 separately from clean part evidence (70% purity).
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from replay_dense_observations import APP, DEFAULT_CACHE, SIM, STRIDE, frozen_index
sys.path.insert(0,str(SIM))
from object_truth import ObjectTruth
from score_entities import POLICY


def mask_matches(masks, labels, nlabels):
    raw=np.bincount(labels[labels>0],minlength=nlabels+1)
    visible=set(np.flatnonzero(raw>=max(1,POLICY['min_visible_fraction']*labels.size)))
    prominent=set(np.flatnonzero(raw>=max(1,POLICY['prominent_fraction']*labels.size)))
    clean=set(); candidates=[]; classes=Counter(); clean_parts=0
    for i,mask in enumerate(masks):
        vals=labels[mask]
        valid=vals[vals>=0]
        if len(valid)<max(POLICY['min_known_points'],len(vals)*POLICY['min_known_fraction']):
            classes['unknown']+=1; continue
        hist=np.bincount(valid,minlength=nlabels+1)
        k=int(np.argmax(hist))
        if hist[k]>=POLICY['min_majority']*len(valid) and k:
            classes['object']+=1; clean_parts+=1
            if k in visible:clean.add(k)
        elif k==0 and hist[k]>=POLICY['min_majority']*len(valid): classes['structure']+=1
        else: classes['mixed']+=1
        for k in visible:
            if hist[k]:
                iou=hist[k]/(len(valid)+raw[k]-hist[k])
                if iou>=.5:candidates.append((iou,i,k))
    matched_inputs=set(); whole=set()
    for _,i,k in sorted(candidates,reverse=True):
        if k not in whole and i not in matched_inputs:
            whole.add(k); matched_inputs.add(i)
    return visible,prominent,clean,whole,classes


def score(run,cache, observation_audit=None):
    keys=frozen_index(run)
    truth=json.loads((run/'probe-keyframe-truth.json').read_bytes())['frames']
    scene=ObjectTruth.from_sdf(run/'world'/'crossmaps_lab.sdf')
    per=defaultdict(lambda:defaultdict(Counter)); classes=Counter()
    evidence=APP/'.runtime'/'collaboration'/('benchmark-'+run.name)/'evidence'
    audit={}
    for key in keys:
        path=evidence/f'frame-{key}.npz'
        with np.load(path,allow_pickle=False) as f,np.load(cache/run.name/f'{key}.npz',allow_pickle=False) as p:
            if str(p['frame_id'])!=key or int(p['stride'])!=STRIDE or str(p['source_digest'])!=hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError('Unexpected cache frame or changed recording')
            r=truth[key]
            meta=json.loads(str(f['metadata'].item()))
            if (meta['id'],meta['robot_id'],meta['stamp_ns'])!=(key,r['robot'],r['stamp_ns']): raise ValueError('Bad capture provenance')
            labels=scene.label(f['depth'],f['K'],np.array(r['T_world_camera']),stride=STRIDE)
            masks=p['masks']
            v,big,c,w,cl=mask_matches(masks,labels,len(scene.instances))
            if observation_audit:
                frame_labels=[]
                for m in masks:
                    sub=labels[m]; total=len(sub); sub=sub[sub>=0]
                    hist=np.bincount(sub,minlength=len(scene.instances)+1)
                    k=int(np.argmax(hist))
                    label=('unknown' if len(sub)<max(6,.5*total) else 'mixed' if hist[k]<.7*len(sub)
                           else scene.instances[k] if k else '<structure>')
                    frame_labels.append(label)
                audit[key]=frame_labels
            classes.update(cl)
            for name,hits in [('visible',v),('clean',c),('whole',w),('small',v-big),('small_whole',w-big),('small_clean',c-big)]:
                per[r['robot']][name].update(hits)
    def both(k,n):
        return set.intersection(*[{t for t,c in v[k].items() if c>=n} for v in per.values()])
    joint=both('visible',1)
    result=dict(run=run.name,captures=len(keys),world_objects=len(scene.instances),jointly_visible=len(joint),
                classes=dict(classes),proposals=sum(classes.values()),local={},
                shared_clean_1=len(both('clean',1)&joint),shared_clean_2=len(both('clean',2)&joint),
                shared_whole_1=len(both('whole',1)&joint),shared_whole_2=len(both('whole',2)&joint),
                missing_whole_names=sorted(scene.instances[k] for k in joint-both('whole',1)))
    for r,counts in sorted(per.items()):
        result['local'][r]={k:dict(unique=len(c),view_count=sum(c.values())) for k,c in counts.items()}
    if observation_audit:
        # Explicit scoring-only output; never store truth inside inference caches.
        with (observation_audit/f'{run.name}.json').open('x') as f:
            json.dump({'run_id':run.name,'annotation':'evaluator_only','frames':audit},f)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path,nargs='+');p.add_argument('--cache',type=Path,default=DEFAULT_CACHE)
    p.add_argument('--observation-audit',type=Path,help='Existing scoring-only output folder, refuses overwrite')
    args=p.parse_args()
    for r in args.run:print(json.dumps(score(r,args.cache,args.observation_audit),sort_keys=True),flush=True)

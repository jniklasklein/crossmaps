"""Route-wide independent depth-band certificates for reversible source-local parents.

Retain only true compact part owners. Never invent pixels under an occluder.
This probe makes NO cross-rover match; exported UVs are current source
measurements, not a filled mask, a bounding box or Gazebo points.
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
from replay_dense_observations import STRIDE
from collab_occluded_parts import SourceOcclusionParents


def route_occlusion_parents(frames,distinct):
    """Emit independent source hypotheses with child-specific current native UVs."""
    by_id={f['id']:f for f in frames}
    grouped=defaultdict(list)
    for f in frames:grouped[f['source_id']].append(f)
    merged=dict(schema='crossmaps-local-occlusion-v1',candidates=[],parents=[])
    for source,series in grouped.items():
        tracker=SourceOcclusionParents(source)
        for f in sorted(series,key=lambda s:(s['stamp_ns'],s['id'])):
            tracker.observe(f,lambda a,b:distinct(by_id[a],by_id[b]))
        for k,rows in tracker.predictions().items():merged[k].extend(rows)
    return merged


def score(pred,frames,run):
    # Load independent geometry only after the predictions were frozen.
    from object_truth import ObjectTruth
    from score_entities import surface_votes,classify,BACKGROUND
    scene=ObjectTruth.from_sdf(run/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    truth=json.loads((run/'probe-keyframe-truth.json').read_bytes())['frames']
    lookup={f['id']:f for f in frames};by_seed=defaultdict(list);rows=[];n=Counter();hard=Counter()
    for r in pred['candidates']:by_seed[r['seed']].append(r)
    for fid,batch in by_seed.items():
        f=lookup[fid]
        gt=scene.label(f['depth'],f['K'],truth[fid]['T_world_camera'],stride=STRIDE)
        measured=defaultdict(list)
        for s in f['surfaces']:
            if s.get('entity_id') is not None:measured[str(s['entity_id'])].append(s['points_camera'])
        named={}
        for k in {k for r in batch for k in r['children']}:
            p=np.vstack(measured[k]);named[k]=classify(surface_votes(p,f['depth'],f['K'],gt,scene.instances,STRIDE),len(p))[0]
        for r in batch:
            a,b=(named[k] for k in r['children'])
            label=('unscored' if a in (None,BACKGROUND) or b in (None,BACKGROUND) else 'same' if a==b else 'different')
            n['tested_'+label]+=1
            neighbor=(label=='different' and all('terracotta_' in name or 'potting_crate' in name for name in (a,b)))
            if neighbor:hard['tested']+=1;hard['accepted']+=int(r['parent'])
            if r['parent']:n['parent_'+label]+=1
            if r['parent'] or neighbor:
                rows.append(dict(**r,seed_seq=f['seq'],labels=[a,b]))
    # Score exactly the pixels the parent exports, not just seed labels.
    # Count each source/frame/pixel once per child; this is a support-purity
    # diagnostic, not a reinterpretation of the independent seed score.
    witness_labels={}
    for parent in pred['parents']:
        combined=defaultdict(Counter);total=Counter()
        for w in parent['witnesses']:
            fid=w['frame'];f=lookup[fid]
            if fid not in witness_labels:
                witness_labels[fid]=scene.label(f['depth'],f['K'],truth[fid]['T_world_camera'],stride=STRIDE)
            gt=witness_labels[fid]
            for child,uv in w['uv'].items():
                xy=np.unique(np.asarray(uv,dtype=int),axis=0)
                if np.any(xy%STRIDE):raise ValueError('Unaligned witness indices')
                x,y=(xy//STRIDE).T;labs=gt[y,x];total[child]+=len(labs)
                combined[child].update(scene.instances[int(i)] if i>0 else BACKGROUND for i in labs if i>=0)
        key=(parent['seed'],parent['children'])
        row=next(r for r in rows if (r['seed'],r['children'])==key)
        row['witness_truth']=[dict(child=k,total=total[k],votes=combined[k],label=classify(combined[k],total[k])[0])
                              for k in parent['children']]
    return dict(counts=n,pot_crate_controls=hard,rows=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--judgments',type=Path,required=True)
    a=p.parse_args()
    for d in (a.output,a.judgments):
        if d.exists() or '.runtime' in d.resolve().parts:p.error('Use a fresh output outside recordings')
    b,frames,_=load_inputs(a.run)
    replay=replay_sources(frames,{'boundaries','compact'})
    pred=route_occlusion_parents(replay,b._distinct_views)
    pred.update(run=a.run.name,captures=len(frames))
    with a.output.open('x') as fp:json.dump(pred,fp,separators=(',',':'),allow_nan=False);fp.write('\n')
    result=score(pred,replay,a.run)
    with a.judgments.open('x') as fp:json.dump(dict(run=a.run.name,**result),fp,indent=2,allow_nan=False);fp.write('\n')

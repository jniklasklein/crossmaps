"""Extra read-only ablations: repeat segment eligibility and capture-local DINO.

The first changes only previously unowned part endpoints; the second changes
only appearance. In neither case is an observation allocated to a neighboring
local ID. Gazebo instance labels are opened after all hypothesis graphs exist.
"""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time

import numpy as np
from part_cues import load_dense_dino, patch_descriptors
from replay_part_groups import fresh_backend, graph, match_step
from score_entities import BACKGROUND, load_cohort
from collab_part_tracklets import tracklet_overrides


def _unit(a):
    a=np.asarray(a,dtype=np.float32)
    if a.ndim!=1 or not len(a) or not np.isfinite(a).all(): return None
    n=np.linalg.norm(a)
    return a/n if n>1e-8 else None


def capture_appearance(frames, ids, model):
    """Mean of unique DINO patch tokens under the observed surface. Not an oracle mask.

    Compare memory and instantaneous appearance in separate feature coordinates
    (cosine of the concatenation = arithmetic mean of cosines). Don't give an
    unmeasured view a fake descriptor, or mix the two encoding spaces.
    """
    out, encoded, replaced = [],0,0
    for f in frames:
        items=[]; dense=None
        for s in f['surfaces']:
            descriptor=None
            if s['quality']>=.3 and ids.get((f['id'],str(s['local_id'])),s['entity_id']) is not None:
                mem=_unit(s.get('dino'))
                if mem is not None:
                    if dense is None:
                        dense=model.encode(np.ascontiguousarray(f['rgb'][:,:,::-1]))
                        if dense is None: raise RuntimeError('Local DINO feature extraction failed')
                        encoded+=1
                    projected=patch_descriptors(dense,s['points_camera'],f['K'])
                    if projected is not None:
                        local=_unit(projected[0])
                        if local is not None:
                            descriptor=np.concatenate((mem,local)) * np.float32(2**-.5)
                            replaced+=1
            items.append(dict(s,dino=descriptor))
        out.append(dict(f,surfaces=items,feature_space_id=f['feature_space_id']+'::capture+memory'))
    return out,dict(encoded_frames=encoded, redescribed_surfaces=replaced)


def tracklet_audit(cohort, assigned):
    # Even correct cross-link precision does not certify all hypothetical local
    # endpoints. Count multi-object observations, structure, and unknowns too.
    by_track=defaultdict(Counter)
    for r in cohort['rows']:
        k=(r['frame'], r['raw_sid'])
        if k in assigned:
            by_track[assigned[k]][r['truth']]+=1
    counts=Counter()
    for labels in by_track.values():
        objects=set(labels)-{None,BACKGROUND}
        known=sum(labels.values())-labels[None]
        if len(objects)>1: outcome='multiple_object_labels'
        elif len(objects)==1 and labels[next(iter(objects))]>=.7*known and known>=2: outcome='one_dominant_object'
        elif not objects and known>=2: outcome='only_structure'
        else: outcome='mixed_or_insufficient'
        counts[outcome]+=1
    return dict(counts)


def experiment(sim_dir, *, dense=True, parts=True):
    from replay_part_links import (load_inputs, compare_arms, audit_points, score_arm,
                                   assignment_index, augment_baseline, snapshot_for_parts)
    b,frames,base=load_inputs(sim_dir)
    tracks=tracklet_overrides(frames,base)
    expanded={**base,**tracks}
    arms=[('unchanged',frames,base),('tracklets',frames,expanded)]
    stats=dict(hypothetical_tracks=len(set(tracks.values())), tracklet_observations=len(tracks))
    if dense:
        config=json.loads((Path(sim_dir)/'coordinator-config.json').read_text())
        if config.get('perception',{}).get('parameters',{}).get('dinov2_model_name')!='dinov2_vits14':
            raise ValueError('Only validated on archived DINOv2 ViT-S/14 recordings.')
        start=time.perf_counter()
        fresh, stats['dino']=capture_appearance(frames,expanded,load_dense_dino())
        stats['dino']['encoding_s']=round(time.perf_counter()-start,2)
        arms.extend([('capture_dino',fresh,base),('capture_dino_and_tracklets',fresh,expanded)])
    predicted={}
    for name,inputs,ids in arms:
        # Optional baseline-only invocation can run before the policy freeze.
        if parts:
            methods=compare_arms(b,inputs,ids,Path(sim_dir).name)
            for mode,result in methods.items():
                predicted[f'{name}/{mode}']=(ids,result)
        else:
            copy=fresh_backend(b)
            start=time.perf_counter()
            match_step(copy,inputs,ids)
            predicted[f'{name}/baseline']=(ids,dict(snapshot=graph(copy,Path(sim_dir).name,name),elapsed_s=time.perf_counter()-start))
    if parts:
        # A temporary part can propose to an EXISTING object on the other rover.
        # Do not invent a shared object from two orphan segments; do not disturb
        # any effective original link or publish unused hypotheses as new IDs.
        original=predicted['unchanged/baseline'][1]
        owners=assignment_index(frames,expanded)
        seeds={owners[k] for k in tracks}
        for name in ('tracklets','capture_dino_and_tracklets'):
            if name+'/additive' not in predicted: continue
            r=predicted[name+'/additive'][1]
            candidates=[e for e in r['snapshot']['entity_links'] if len(seeds.intersection(e['members']))==1]
            edges=augment_baseline(original['snapshot'],dict(entity_links=candidates))
            scoped=seeds.intersection(m for e in edges for m in e['members'])
            restricted={**base, **{k:v for k,v in tracks.items() if owners[k] in scoped}}
            h=snapshot_for_parts(Path(sim_dir).name,'cross_supported',edges,frames,restricted)
            predicted[name+'/known_anchor']=(restricted,dict(snapshot=h,elapsed_s=r['elapsed_s']+original['elapsed_s']))
    cohort=load_cohort(sim_dir)
    stats['track_labels']=tracklet_audit(cohort,tracks)
    votes=audit_points(sim_dir,frames,{name:r for name,(_,r) in predicted.items()})
    results={}
    for name,(ids,r) in predicted.items():
        score=score_arm(cohort,ids,r,votes)
        for link in score['links']:
            ends=link['witness']['endpoints']
            link['witness_neighbor_spill']=any(end['neighbor_spill'] for end in ends)
            link['witness_unobserved']=any(end['labeled_points']==0 for end in ends)
            del link['witness']  # full per-point audit available in the primary three-arm probe
        results[name]=score
    return dict(run_id=cohort['run_id'],frames=len(frames),stats=stats,arms=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sim_dir',type=Path); p.add_argument('--no-dense',action='store_true')
    p.add_argument('--baseline-only',action='store_true')
    p.add_argument('--output',type=Path,help='Create a new analysis JSON; never overwrite an existing report')
    a=p.parse_args()
    payload=experiment(a.sim_dir,dense=not a.no_dense,parts=not a.baseline_only)
    if a.output is None:
        print(json.dumps(payload,indent=2,allow_nan=False))
    else:
        with a.output.open('x') as stream:
            json.dump(payload,stream,indent=2,allow_nan=False); stream.write('\n')

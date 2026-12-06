"""Exploratory synthesis, defined AFTER seeing the individual-arm maze scores.

Read-only. Never upgrades a candidate on retrieval similarity alone. Keep
active, compatible pooled links first; next try part-level capture descriptors
between mature owners; last allow one previously unowned repeated raw segment
to match a mature endpoint. Never seed-to-seed, never reassign an owned part.
"""
import argparse
import json
from pathlib import Path
import time
import numpy as np

from replay_part_extensions import capture_appearance
from replay_part_links import (assignment_index, augment_baseline, audit_points,
                              compare_arms, load_inputs, score_arm, snapshot_for_parts)
from replay_part_groups import delayed_memberships
from score_entities import load_cohort
from collab_part_tracklets import tracklet_overrides
from collab_part_appearance import CAPTURE_DINO_VERSION


def prepare_appearance(frames, *, allow_encoding=False):
    """Use native recorded tokens or explicitly reconstruct from the original RGB.

    No model call in the dashboard scorer. The legacy path encodes every eligible
    measured surface regardless of any future change to ownership.
    """
    if frames and all(f.get('capture_dino_version')==CAPTURE_DINO_VERSION for f in frames):
        fresh=[]
        for f in frames:
            surfaces=[]
            for s in f['surfaces']:
                mem,shot=(s.get(k) for k in ('dino','capture_dino'))
                combined=None
                if mem is not None and shot is not None:
                    mem,shot=np.asarray(mem),np.asarray(shot)
                    a,b=np.linalg.norm(mem),np.linalg.norm(shot)
                    if a>1e-8 and b>1e-8 and np.isfinite(a) and np.isfinite(b):
                        combined=np.concatenate((mem/a,shot/b))*np.float32(2**-.5)
                surfaces.append(dict(s,dino=combined))
            fresh.append(dict(f,surfaces=surfaces,feature_space_id=f['feature_space_id']+'::capture+memory'))
        return fresh,'native'
    if not allow_encoding: return None,'unrecorded'
    from part_cues import load_dense_dino
    all_sites={(f['id'],str(s['local_id'])):True for f in frames for s in f['surfaces']}
    return capture_appearance(frames,all_sites,load_dense_dino())[0],'reconstructed'


def layer(b,frames,fresh,base,run,*,baseline=None):
    start=time.perf_counter()
    legacy = baseline or compare_arms(b,frames,base,run,('baseline',))['baseline']
    part = compare_arms(b,fresh,base,run,('anchor',))['anchor']
    # No historical decisions imported; attach the source of each accepted link.
    def tag(snapshot,origin):
        return dict(snapshot,entity_links=[dict(e,layer=origin) for e in snapshot['entity_links']])
    merged=augment_baseline(tag(legacy['snapshot'],'existing'),tag(part['snapshot'],'capture_part'))
    parent=snapshot_for_parts(run,'mature_parts',merged,frames,base)
    seeds=tracklet_overrides(frames,base)
    expanded={**base,**seeds}
    owners=assignment_index(frames,expanded)
    seed_parents={owners[k] for k in seeds}
    if seeds:
        arm=compare_arms(b,frames,expanded,run,('baseline','anchor','additive'))['additive']['snapshot']
        edges=[dict(e,layer='one_unassigned_part') for e in arm['entity_links']
               if len(seed_parents.intersection(e['members']))==1]
        merged=augment_baseline(parent,dict(entity_links=edges))
    # Source identities don't get changed, including ones not used in this graph.
    used={m for e in merged for m in e['members']} & seed_parents
    ids={**base, **{k:v for k,v in seeds.items() if owners[k] in used}}
    final=snapshot_for_parts(run,'layered',merged,frames,ids)
    return dict(snapshot=final,elapsed_s=time.perf_counter()-start),ids


def evaluate(sim_dir, *, prefix=False):
    b,frames,base=load_inputs(sim_dir)
    config=json.loads((sim_dir/'coordinator-config.json').read_text())
    if config.get('perception',{}).get('parameters',{}).get('dinov2_model_name')!='dinov2_vits14':
        raise ValueError('Unknown DINO configuration')
    run=sim_dir.name
    fresh,source=prepare_appearance(frames,allow_encoding=True)
    steps={}
    for n in (range(1,len(frames)+1) if prefix else [len(frames)]):
        ids=base if n==len(frames) else delayed_memberships(frames[:n])
        steps[n]=layer(b,frames[:n],fresh[:n],ids,run)
    # Truth labels actual measured optical supports AFTER the decisions have been generated.
    cohort=load_cohort(sim_dir)
    votes=audit_points(sim_dir,frames,{n:r for n,(r,_) in steps.items()})
    bad=[]; ever=set(); spills=set(); unknown=set(); wrong_edges=set()
    for n,(r,ids) in steps.items():
        if n<len(frames):
            keys={f['id'] for f in frames[:n]}
            scored_cohort=dict(cohort,rows=[x for x in cohort['rows'] if x['frame'] in keys])
        else: scored_cohort=cohort
        score=score_arm(scored_cohort,ids,r,votes)
        for link in score['links']:
            if not link['effective']:continue
            if link['parent_class']=='unscored': unknown.add(link['id'])
            if link['parent_class']=='different':
                wrong_edges.add(link['id']); bad.append((n,link['id'],link['truth']))
            if any(q['neighbor_spill'] for q in link['witness']['endpoints']):spills.add(link['id'])
        ever.update(score['accepted']['recovered_names'])
    return dict(run=run,frames=len(frames),appearance=source,prefixes=len(steps),ever_correct=sorted(ever),
                ever_wrong=len(wrong_edges),ever_unscored=len(unknown),ever_spill=len(spills),wrong_events=bad,
                terminal=score)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sim_dir',type=Path);p.add_argument('--prefix',action='store_true');p.add_argument('--output',type=Path)
    a=p.parse_args(); result=evaluate(a.sim_dir,prefix=a.prefix)
    if a.output is None: print(json.dumps(result,indent=2,allow_nan=False))
    else:
        with a.output.open('x') as handle: json.dump(result,handle,indent=2,allow_nan=False)

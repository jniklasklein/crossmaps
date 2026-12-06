"""Sparse chronological stress test, no terminal estimated camera poses in prediction.

Keep the recorded local observations. Re-estimate shared geometry in receipt
order. Only after saving predictions judge them and exclude the owners already
published by the original recorded map at that exact prefix. This comparison
is not an integrated shadow-on/off deployment or a measurement on every tick.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path

from replay_part_links import load_inputs
from replay_patch_return import GeometryBackend
from score_entities import load_cohort
from score_scene_graph import observation_votes, node_names, validated_scene_history
from score_owner_conversion import trusted
from shadow_repeatable_surface_gate import predict_arms


def grade_prefix(edges,published,names,sources):
    groups=defaultdict(lambda:defaultdict(set))
    for u,g in published.items():
        if names.get(u):groups[g][names[u]].add(sources[u])
    known={n for by_name in groups.values() if len(by_name)==1 for n,rs in by_name.items() if len(rs)==2}
    decisions={};new=set();wrong=[]
    for u,v in edges:
        if u in published or v in published:continue
        n,m=names.get(u),names.get(v)
        if None in (n,m):outcome='ungraded'
        elif n!=m:
            outcome='wrong';wrong.append([n,m])
        else:
            outcome='same'
            if n not in known:new.add(n)
        decisions[u,v]=outcome
    return decisions,sorted(new),wrong


def evaluate(path):
    seed,frames,_=load_inputs(path)
    cut=(path/'probe-estimator-cutoff.json').read_bytes()
    digest=hashlib.sha256(cut).hexdigest()
    if digest!=json.loads((path/'probe-keyframe-truth.json').read_bytes())['estimator_cutoff_sha256']:
        raise ValueError('Mismatched geometry cutoff')
    cutoff=json.loads(cut);order=list(cutoff['frames'])
    if order!=[f['id'] for f in frames]:raise ValueError('Order differs from validated recording')
    steps,error=validated_scene_history(cutoff,path.name,order)
    if steps is None:raise ValueError('Published scene history unavailable: '+str(error))
    backend=GeometryBackend(seed.config)
    predicted={}
    keys=('robot_id','session_id','seq','stamp_ns','rgb_stamp_ns','received_monotonic','T_local_camera','T_camera_base',
          'calibration_id','feature_space_id','rgb','depth','K','global_descriptor','points_camera','colors',
          'surfaces','part_mask_pairs','capture_dino_version','pose_quality')
    for i,f in enumerate(frames,1):
        backend.ingest({k:f[k] for k in keys if k in f})
        if i%10 and i!=len(frames):continue
        # Recomputed submap ID and capture pose, not those from the frozen end state.
        fs=list(backend.keyframes.values())
        aligned={x['robot_id'] for x in fs if backend.submaps[x['submap_id']]['aligned']}
        if len(aligned)==2:
            edges=predict_arms(backend,fs)['split_size_contact']
        else:edges=set()
        predicted[i]=dict(edges=sorted(edges),retained=len(fs),aligned=len(aligned))
    cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True)
    measured={fid:node_names(v) for fid,v in observation_votes(cohort,frames).items()}
    votes=defaultdict(Counter);published={};sources={};records=[]
    all_pairs=defaultdict(set)
    for i,((fid,delta),f) in enumerate(zip(steps,frames),1):
        for u,n in measured.get(fid,{}).items():
            votes[u][n]+=1;sources[u]=f['robot_id']
        for u,g in delta:
            if g is None:del published[u]
            else:published[u]=g
        if i not in predicted:continue
        row=predicted[i];names={u:trusted(v) for u,v in votes.items()}
        decisions,new,wrong=grade_prefix(row['edges'],published,names,sources)
        for pair,outcome in decisions.items():all_pairs[pair].add(outcome)
        records.append(dict(capture=i,retained=row['retained'],aligned_sources=row['aligned'],free_pairs=len(decisions),
                            decisions=dict(Counter(decisions.values())),newly_named=new,wrong=wrong))
    return dict(run=path.name,cutoff_sha256=digest,scope='Every tenth capture and terminal, causal re-estimation of geometry on saved inputs; compare with recorded same-prefix occupancy, no runtime auto-promotion. Same physical object counted once per prefix, not independent episodes.',
                prefixes=records,distinct_unoccupied_owner_pairs=len(all_pairs),
                ever_judged_wrong=sum('wrong' in outcomes for outcomes in all_pairs.values()),
                never_graded=sum(outcomes=={'ungraded'} for outcomes in all_pairs.values()))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    value=json.dumps(evaluate(a.run.resolve()),indent=2,allow_nan=False)+'\n'
    with a.output.open('x') as out:out.write(value)

"""Why did named furnishings remain local? Offline audit of a frozen maze cohort.

Ground truth attributes failures *after* production generated entity evidence.
The oracle-pose column is a diagnostic counterfactual, never a matching signal.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from replay_part_links import load_inputs
from score_entities import POLICY, load_cohort, surface_votes
from collab_backend import cosine, identifier
from collab_geometry import nearest, transform


STAGES=('no pure owners on both sides','descriptor space','support center distance','pooled DINO','pooled CLIP',
        'pooled bidirectional overlap','no paired capture passes appearance + fine geometry',
        'no two independent matching capture pairs','passes pooled and paired gates')


def pure_owner_funnel(results):
    stages=defaultdict(list)
    for name,row in results.items():
        def pure(robot, local_id):
            vote=row['competing_truth_labels'][robot][local_id]
            return vote.get(name,0)>=POLICY['min_majority']*sum(vote.values()) and vote.get(name,0)>0
        valid=[p['first_gate'] for p in row['pairs'] if pure('rover_a',p['A']) and pure('rover_b',p['B'])]
        # The strongest true-labeled owner pair, not multiple votes for fragments.
        stages[max(valid,key=STAGES.index,default=STAGES[0])].append(name)
    return {s:sorted(names) for s,names in stages.items()}


def pair_metrics(b, a, c):
    distance=b.config['entity_distance']
    overlap=lambda p,q,rad:min(float((nearest(p,q)[0]<rad).mean()),float((nearest(q,p)[0]<rad).mean()))
    center=float(np.linalg.norm(np.median(a['points'],axis=0)-np.median(c['points'],axis=0)))
    dino,clip=cosine(a['dino'],c['dino']),cosine(a['clip'],c['clip'])
    pooled=overlap(a['points'],c['points'],distance)
    passed,diverse=b._paired_witness(a,c)
    best_fine=max((overlap(p,q,distance*.5) for p in a['witness_points'].values()
                   for q in c['witness_points'].values() if min(len(p),len(q))>=3),default=0.)
    if a['feature_space_id']!=c['feature_space_id']: gate='descriptor space'
    elif center>1.5: gate='support center distance'
    elif dino is None or dino<b.config['entity_dino_similarity']: gate='pooled DINO'
    elif clip is not None and clip<b.config['entity_clip_similarity']: gate='pooled CLIP'
    elif pooled<b.config['entity_overlap']: gate='pooled bidirectional overlap'
    elif not passed: gate='no paired capture passes appearance + fine geometry'
    elif not diverse: gate='no two independent matching capture pairs'
    else: gate='passes pooled and paired gates'
    return dict(first_gate=gate,centroid_m=round(center,3),dino=None if dino is None else round(dino,3),
                clip=None if clip is None else round(clip,3),pooled_overlap=round(pooled,3),
                best_fine_geometry_overlap=round(best_fine,3),passing_capture_pairs=len(passed),independent=diverse)


def oracle_points(e,b,truth):
    # Undo each optimized estimated pose separately, then reproject using the
    # frozen optical pose. Keep original selected captures/sparsity and features.
    from collab_geometry import voxel_sample
    points={}
    for key,p in e['witness_points'].items():
        f=b.keyframes[key];sub=b.submaps[f['submap_id']]
        estimate=sub['T_world_submap']@f['T_submap_camera']
        delta=np.asarray(truth[key]['T_world_camera'])@np.linalg.inv(estimate)
        points[key]=transform(p,delta)
    return dict(e,witness_points=points,points=voxel_sample(np.vstack(list(points.values())),size=.06,limit=400)[0])


def appearance_span(left,right,key):
    a=[s[key] for s in left if s.get(key) is not None]
    b=[s[key] for s in right if s.get(key) is not None]
    scores=[score for u in a for v in b if (score:=cosine(u,v)) is not None]
    if not scores:return None
    return dict(min=round(min(scores),3),median=round(float(np.median(scores)),3),max=round(max(scores),3),
                pooled=round(cosine(np.mean(a,axis=0),np.mean(b,axis=0)),3))


def explicit_pair(ids,b,entities,frames,memberships,truth,scene):
    obs=[]; counts=[]; endpoints=[]
    for eid,robot in zip(ids,('rover_a','rover_b')):
        surfaces=[]; samples=[]; endpoint=None
        for f in frames:
            if f['robot_id']!=robot:continue
            ss=[s for s in f['surfaces'] if str(s['entity_id'] or memberships.get((f['id'],s['local_id'])))==eid]
            if not ss:continue
            endpoint=entities.get(identifier('entity',robot,f['session_id'],eid))
            labels=scene.label(f['depth'],f['K'],np.asarray(truth[f['id']]['T_world_camera']),stride=POLICY['stride'])
            for s in ss:
                p=s['points_camera']
                votes=surface_votes(p,f['depth'],f['K'],labels,scene.instances,POLICY['stride'])
                samples.append(dict(seq=f['seq'],fid=f['id'],sid=s['local_id'],n=len(p),votes=dict(votes)))
                surfaces.append(s)
        obs.append(surfaces);counts.append(samples);endpoints.append(endpoint)
    if not all(endpoints):return dict(samples=counts,reason='missing source-local evidence')
    return dict(samples=counts,pair=pair_metrics(b,*endpoints),appearance={
        k:appearance_span(*obs,k) for k in ('dino','capture_dino')})


def diagnose(path,names,inspect=(),all_furnishings=False):
    b,frames,memberships=load_inputs(path)
    entities=b._entity_evidence()
    cohort=load_cohort(path,physical_surfaces=True)
    truth=json.loads((path/'probe-keyframe-truth.json').read_bytes())['frames']
    sessions={f['robot_id']:f['session_id'] for f in frames}
    if all_furnishings:
        visible=[set().union(*by_frame.values()) for by_frame in cohort['visibility'].values()]
        names=sorted(t for t in set.intersection(*visible) if not t.startswith('architecture/'))
    result={}
    for name in names:
        owners=defaultdict(Counter); unresolved=Counter(); visible={}
        votes=defaultdict(Counter)
        for row in cohort['rows']:
            eid=row['raw_eid']
            if eid is None:eid=memberships.get((row['frame'],row['raw_sid']))
            if eid is not None and row['truth'] is not None:votes[row['robot'],str(eid)][row['truth']]+=1
            if row['truth']!=name:continue
            if eid is None:unresolved[row['robot']]+=1
            else:owners[row['robot']][str(eid)]+=1
        for r,v in cohort['visibility'].items():visible[r]=sum(name in seen for seen in v.values())
        def endpoint(r,e):
            return entities.get(identifier('entity',r,sessions[r],e))
        pairs=[]
        for a_id in owners['rover_a']:
            a=endpoint('rover_a',a_id)
            for b_id in owners['rover_b']:
                c=endpoint('rover_b',b_id)
                if not a or not c:continue
                pair=pair_metrics(b,a,c)
                oracle=pair_metrics(b,oracle_points(a,b,truth),oracle_points(c,b,truth))
                pair.update(A=a_id,B=b_id,oracle=oracle)
                pairs.append(pair)
        result[name]=dict(visible_captures=visible,unassigned_surface_observations=dict(unresolved),
                          owner_observation_counts={r:dict(v) for r,v in owners.items()},
                          competing_truth_labels={r:{e:dict(votes[r,e]) for e in es} for r,es in owners.items()},
                          pairs=pairs)
    details={}
    if inspect:
        from object_truth import ObjectTruth
        scene=ObjectTruth.from_sdf(path/'world/crossmaps_lab.sdf',physical_surfaces=True)
        for pair in inspect:
            ids=pair.split(':')
            if len(ids)!=2 or not all(ids):raise ValueError('--inspect takes A_LOCAL:B_LOCAL')
            details[pair]=explicit_pair(ids,b,entities,frames,memberships,truth,scene)
    return dict(run=path.name,frames=len(frames),scope='frozen truth cohort; true labels for diagnostics only',
                targets=result,explicit_pairs=details,pure_owner_funnel=pure_owner_funnel(result))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('names',nargs='*',default=['tile_atrium/potting_crate','tile_atrium/watering_can'])
    parser.add_argument('--inspect',action='append',default=[],help='Include surface-point truth votes and descriptors for A_LOCAL:B_LOCAL')
    parser.add_argument('--all-furnishings',action='store_true',help='Report gate breakdown across jointly visible furnishings')
    args=parser.parse_args()
    print(json.dumps(diagnose(args.run,args.names,args.inspect,args.all_furnishings),indent=2,allow_nan=False))

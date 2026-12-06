"""Judge the *actual paired points* on all output correspondences; no alternative membership fit."""
import argparse
from collections import Counter,defaultdict
import json
from pathlib import Path
import time
import numpy as np

from replay_part_links import load_inputs
from collab_surface_correspondence import surface_correspondences
from object_truth import ObjectTruth
from score_entities import classify,surface_votes,POLICY,BACKGROUND


def run(path):
    truth=json.loads((path/'probe-keyframe-truth.json').read_bytes())
    if not truth.get('estimator_cutoff_sha256'):raise ValueError('Original frozen estimator geometry is required')
    b,frames,_=load_inputs(path); by_id={f['id']:f for f in frames}
    sessions={f['robot_id']:f['session_id'] for f in frames if b.robots.get(f['robot_id'])==f['source_id']}
    poses={f['id']:sm['T_world_submap']@f['T_submap_camera'] for f in frames if (sm:=b.submaps[f['submap_id']])['aligned']}
    started=time.perf_counter()
    pred=surface_correspondences(frames,poses,sessions,factors=b.constraints.values(),excluded=b.entity_exclusions)
    elapsed=time.perf_counter()-started
    # Truth enters only AFTER predictions, cutoff selection and ranking.
    scene=ObjectTruth.from_sdf(path/'world/crossmaps_lab.sdf',physical_surfaces=True)
    labels={};counts=Counter();targets=defaultdict(list);errors=[];mixed=[]
    point_outcomes=Counter(); target_rows={}; point_cache={}; follow_summary=Counter(); follow_points=Counter()
    revisit_file=path/'scene-graph-evaluation.json'
    control={}
    if revisit_file.exists():
        measured=json.loads(revisit_file.read_bytes())
        if measured.get('cutoff_sha256')!=truth['estimator_cutoff_sha256']:raise ValueError('Different return cohort')
        control=(measured.get('atrium_revisit') or {}).get('targets',{})
    return_map=defaultdict(lambda: defaultdict(set))
    if set(truth['frames'])!=set(by_id) or truth['run_id']!=path.name:raise ValueError('Mismatched cohort')
    for row in pred['relations']:
        witnesses=[];spill=False;point_counts=Counter();mismatches=Counter()
        for w in row['witnesses']:
            names=[];points_by_side=[]
            for i,fid in enumerate(w['frames']):
                f=by_id[fid];gt=truth['frames'][fid]
                if f['robot_id']!=gt['robot'] or f['stamp_ns']!=gt['stamp_ns']:raise ValueError('Capture mismatch')
                if fid not in labels:labels[fid]=scene.label(f['depth'],f['K'],np.asarray(gt['T_world_camera']),stride=POLICY['stride'])
                sid=row['endpoints'][i]['segment_id']
                seg,=[s for s in f['surfaces'] if str(s['local_id'])==sid]
                indices=w['support_indices'][i];points=np.asarray(seg['points_camera'])[indices]
                votes=surface_votes(points,f['depth'],f['K'],labels[fid],scene.instances,POLICY['stride'])
                names.append(classify(votes,len(points))[0])
                ps=[]
                for ix,p in zip(indices,points):
                    k=(fid,sid,ix)
                    if k not in point_cache:
                        point_cache[k]=next(iter(surface_votes(p[None],f['depth'],f['K'],labels[fid],scene.instances,POLICY['stride'])),None)
                    ps.append(point_cache[k])
                points_by_side.append(ps)
                top=votes.most_common(2)
                if len(top)>1 and top[1][1]>=max(2,.2*sum(votes.values())):spill=True
            witnesses.append(names)
            for na,nb in zip(*points_by_side):
                category='unknown' if na is None or nb is None else 'different' if na!=nb else 'structure_only' if na==BACKGROUND else 'same_named'
                point_counts[category]+=1
                if category=='different':mismatches[na+' vs '+nb]+=1
        judged=set(n for pair in witnesses for n in pair if n is not None)
        status=('different' if len(judged)>1 else 'unscored' if not all(n is not None for pair in witnesses for n in pair)
            else 'structure_only' if judged=={BACKGROUND} else 'same')
        counts[status]+=1
        if status=='same':targets[next(iter(judged))].append(row['id'])
        if status=='different':errors.append(dict(id=row['id'],names=witnesses))
        if spill:mixed.append(row['id'])
        point_outcomes.update(point_counts)
        if status=='same' and next(iter(judged)).startswith('tile_atrium/'):
            target_rows[row['id']]=dict(name=next(iter(judged)),endpoints=row['endpoints'],frames=[w['frames'] for w in row['witnesses']],
                parents=[w['parent_local_ids'] for w in row['witnesses']],point_outcomes=point_counts,point_mismatches=mismatches)
        for obs in row['reobservations']:
            fid,sid=obs['frame'],obs['segment_id'];f=by_id[fid];gt=truth['frames'][fid]
            if f['robot_id']!=gt['robot'] or f['stamp_ns']!=gt['stamp_ns']:raise ValueError('Follow-up capture mismatch')
            if fid not in labels:labels[fid]=scene.label(f['depth'],f['K'],np.asarray(gt['T_world_camera']),stride=POLICY['stride'])
            seg,=[s for s in f['surfaces'] if str(s['local_id'])==sid]
            points=np.asarray(seg['points_camera'])[obs['support_indices']]
            votes=surface_votes(points,f['depth'],f['K'],labels[fid],scene.instances,POLICY['stride'])
            name=classify(votes,len(points))[0]
            if status=='same':
                origin=next(iter(judged)); follow_points['same']+=votes[origin];follow_points['different']+=sum(votes.values())-votes[origin];follow_points['unknown']+=len(points)-sum(votes.values())
            else:origin=None
            disposition='unknown_origin' if origin is None else 'unknown' if name is None else 'same' if origin==name else 'different'
            follow_summary[disposition]+=1
            if disposition!='same' or name not in control:continue
            capture=control[name]['by_source'][f['robot_id']]
            for leg in ('before','after'):
                if capture.get(leg)==fid:
                    return_map[name][leg+':'+f['robot_id']].add(row['id'])
    return dict(run=path.name,cutoff=truth['estimator_cutoff_sha256'],elapsed_seconds=round(elapsed,3),
        coverage=pred['coverage'],relation_count=len(pred['relations']),counts=counts,distinct_same_instances=len(targets),
        same_named_parts=targets,contradictions=errors,mixed_witnesses=mixed,
        all_point_outcomes=point_outcomes,atrium_details=target_rows,follow_summary=follow_summary,follow_points_from_named_origin=follow_points,
        qualified_return_follows={name:{leg:sorted(ids) for leg,ids in rows.items()} for name,rows in return_map.items()})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path,nargs='+');p.add_argument('--output',type=Path)
    args=p.parse_args();s=json.dumps([run(x.resolve()) for x in args.runs],indent=2,allow_nan=False)
    if args.output:
        with args.output.open('x') as f:f.write(s+'\n')
    else:print(s)

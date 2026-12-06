"""Nonbinding whole-scene replay. Join object/planar evidence BEFORE scoring.

This terminal replay does not alter any maps. The CLI defaults to temporary
caches. Persistent caches/full predictions are optional for development.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import signal

import numpy as np


def route_heads(objects, planes, load_masks):
    """Alias object-shaped crops to a shared surface only on *both* endpoints.

    Neither a predicted class nor the fact that two patches lie on similar
    planes is sufficient. They must agree with the measured pixels of the SAME
    independently linked surface. Never create a new identity by transitivity.
    """
    candidates = defaultdict(list)
    for p in planes:
        if p['state'] != 'confirmed':continue
        for m in p['members']:
            for w in m['witnesses']:
                candidates[w['frame_id']].append((p['id'], int(w['obs_id'])))
    requested = defaultdict(set)
    for p in objects:
        for m in p['members']:
            for w in m['witnesses']:
                requested[w['frame_id']].add(int(w['obs_id']))
    associations = {}
    for fid, indexes in requested.items():
        if not candidates.get(fid):continue
        om, pm = load_masks(fid)
        for i in indexes:
            m=om[i]; n=int(m.sum())
            if not n:continue
            votes=defaultdict(int)
            for plane,j in candidates[fid]:
                votes[plane]+=int(np.count_nonzero(m & pm[j]))
            winners = [k for k,v in votes.items() if v>=.66*n]
            if len(winners)==1:associations[fid,i]=winners[0]
    aliases, kept={}, []
    for p in objects:
        owners=[]
        for m in p['members']:
            frames=defaultdict(set)
            for w in m['witnesses']:
                f=w['frame_id'];frames[f].add(associations.get((f,int(w['obs_id']))))
            votes=Counter(next(iter(values)) for values in frames.values() if len(values)==1 and None not in values)
            owners.append({k for k,n in votes.items() if n>=.7*len(frames)})
        both=set.intersection(*owners)
        if len(both)==1:aliases[p['id']]=next(iter(both))
        else:kept.append(p)
    return kept,aliases


def typed(p, head):
    return dict(p,id=head+':'+p['id'],role=p.get('kind','furnishing') if head=='plane' else 'furnishing',
                members=[dict(m,witnesses=[dict(w,obs_id=head+':'+str(w['obs_id'])) for w in m['witnesses']])
                         for m in p['members']])


def registered_predictions(objects,planes,guard,load):
    """An uncertain shared transform permits review, never confirmed IDs."""
    if guard['healthy']:
        kept,aliases=route_heads(objects,planes,load)
    else:
        kept,aliases=objects,{}
    rows=[typed(p,'dense') for p in kept]+[typed(p,'plane') for p in planes]
    if not guard['healthy']:
        rows=[dict(p,state='provisional',reason='registration_not_corroborated') for p in rows]
    return rows,aliases


def evaluate(run, object_root, plane_root, objects=None, planes=None, estimate_path=None):
    from replay_dense_observations import generate
    from replay_dense_links import replay as replay_objects
    from replay_dense_enclosures import replay as gather_parts
    from replay_structural_entities import replay as replay_planes
    from score_dense_links import label_run, judge_cache, score_predictions, by_family
    from dense_registration_gate import registration_guard
    from replay_part_links import load_inputs
    def digest(paths):
        h=hashlib.sha256()
        for path in paths:
            h.update(path.name.encode()+b'\0'+path.read_bytes())
        return h.hexdigest()
    if objects is None:
        generate(run,object_root)
        objects=replay_objects(run,object_root)
    if planes is None:planes=replay_planes(run,plane_root)
    if not (objects['run_id']==planes['run_id']==run.name):raise ValueError('Wrong recording')
    if any(p.get('parts') for p in objects['predictions']):raise ValueError('Provide raw, pre-parent object predictions')
    backend,frames,_=load_inputs(run)
    poses={}
    for f in frames:
        s=backend.submaps[f['submap_id']]
        if s['aligned']:
            rel=f.get('T_submap_camera')
            if rel is None:rel=np.linalg.inv(s['T_local_submap'])@f['T_local_camera']
            poses[f['id']]=s['T_world_submap']@rel
    guard=registration_guard([f for f in frames if f['id'] in poses],poses)
    del backend,frames
    if guard['healthy']:
        objects=gather_parts(run,object_root,objects)
    def load(fid):
        with np.load(object_root/run.name/(fid+'.npz'),allow_pickle=False) as oo, np.load(plane_root/run.name/(fid+'.npz'),allow_pickle=False) as pp:
            return oo['masks'],pp['masks']
    predicted,aliases=registered_predictions(objects['predictions'],planes['predictions'],guard,load)
    if estimate_path:
        estimate_path.write_text(json.dumps(dict(run_id=run.name,scope='estimated_rgbd_identity_replay',
            predictions=predicted,structural_aliases={'dense:'+k:'plane:'+v for k,v in aliases.items()},
            registration=guard),allow_nan=False)+'\n')
    # Evaluator starts only after all predictions are final.
    gt=label_run(run,physical_surfaces=True)
    annotations={}; ceilings={}
    for head,cache in [('dense',object_root),('plane',plane_root)]:
        obs,shared,support=judge_cache(cache,run,gt)
        annotations.update({(f,head+':'+j):v for (f,j),v in obs.items()})
        ceilings[head]={k:by_family({'recovered':support[k]},shared) for k in ('any_part_both','mask_iou50_both')}
    summaries={}
    for name,group in [('confirmed',[p for p in predicted if p['state']=='confirmed']),('including_provisional',predicted)]:
        scored=score_predictions(group,annotations,shared)
        roles={p['id']:p['role'] for p in group}
        cls=lambda t: 'wall' if t.startswith('architecture/wall/') else 'floor' if t.startswith('architecture/floor/') else 'furnishing'
        same=[l for l in scored['links'] if l['outcome']=='correct']
        correct=[l for l in same if cls(l['truth'][0])==roles[l['id']]]
        clean=[l for l in correct if not (l['conflicting_objects'] or l['neighbor_spill'])]
        names={l['truth'][0] for l in correct}; strict={l['truth'][0] for l in clean}
        scored.update(physical_recall_by_family=by_family(scored,shared),
                      typed_recall_by_family=by_family({'recovered':names},shared),
                      clean_typed_recall_by_family=by_family({'recovered':strict},shared),
                      typed_unique=len(names), typed_unique_precision=len(names)/len(group) if group else None,
                      typed_f1=2*len(names)/(len(group)+len(shared)) if group or shared else None,
                      right_identity_wrong_role=len(same)-len(correct),
                      conflicting_tracks=sum(l['conflicting_objects'] for l in scored['links']))
        summaries[name]=scored
    here=Path(__file__).resolve().parent
    return dict(schema=1,policy='dense-plus-structural-replay-v1',run_id=run.name,captures=len(gt[0]),
                registration={k:guard[k] for k in ('healthy','supporting_pairs','distinct_pairs','reason')},
                enclosure_parents=sum(bool(p.get('parts')) for p in objects['predictions']),
                source_fingerprints=dict(inference=digest([here/n for n in ('replay_scene_entities.py','replay_dense_links.py',
                    'replay_dense_enclosures.py','replay_dense_observations.py','replay_structural_entities.py','dense_registration_gate.py')]+
                    [here.parents[2]/'crossmaps_dino_experimental/collab_structural_surfaces.py']),
                    judge=digest([here/'score_dense_links.py',here/'score_entities.py',here.parent/'object_truth.py']),
                    terminal_sample=digest([run/'probe-keyframe-truth.json'])),
                scope='terminal_estimated_pose_shadow',structural_aliases=len(aliases),
                ceilings=ceilings,results=summaries)


def compact(result):
    keys=('predictions','shared_visible','unique_correct','typed_unique','typed_unique_precision','typed_f1',
          'typed_recall_by_family','clean_typed_recall_by_family','outcomes','right_identity_wrong_role','conflicting_tracks')
    return {**{k:result[k] for k in ('schema','run_id','captures','policy','scope','structural_aliases','source_fingerprints','enclosure_parents','registration')},
            'results':{k:{f:r[f] for f in keys} for k,r in result['results'].items()}}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path,required=True,help='Bounded compact JSON for dashboard')
    p.add_argument('--details',type=Path,help='Optional detailed score for analysis')
    p.add_argument('--predicted-ids',type=Path,help='Optional reversible ID/witness export generated before ground-truth scoring')
    p.add_argument('--object-root',type=Path);p.add_argument('--plane-root',type=Path)
    p.add_argument('--object-predictions',type=Path);p.add_argument('--plane-predictions',type=Path)
    a=p.parse_args()
    # The simulation launcher terminates its own worker process group on stop.
    # Unwind TemporaryDirectory even if stopped halfway through the replay.
    def stop(*_):
        raise SystemExit(143)
    signal.signal(signal.SIGTERM,stop)
    read=lambda f:json.loads(f.read_bytes()) if f else None
    with tempfile.TemporaryDirectory(prefix='crossmaps-scene-replay-') as scratch:
        r=evaluate(a.run.resolve(),a.object_root or Path(scratch)/'objects',a.plane_root or Path(scratch)/'planes',
                   read(a.object_predictions),read(a.plane_predictions),a.predicted_ids)
    s=compact(r)
    with tempfile.NamedTemporaryFile(mode='w',dir=a.output.parent,delete=False) as f:
        try:
            json.dump(s,f,allow_nan=False,indent=2);f.write('\n');f.close();os.replace(f.name,a.output)
        finally:Path(f.name).unlink(missing_ok=True)
    if a.details:a.details.write_text(json.dumps(r,allow_nan=False,indent=2)+'\n')
    print(json.dumps(s['results']['confirmed'],allow_nan=False))


if __name__=='__main__':main()

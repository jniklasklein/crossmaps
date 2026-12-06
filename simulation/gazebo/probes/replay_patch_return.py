"""Causal geometry + patch replay at independently selected held-out return captures.

Starts a blank estimator; uses original arrival order of retained RGB-D/local poses
only. No terminal poses, accepted loops, world coordinates or object names enter
the replay. The source perception is archived, not rerun from raw sensor traffic.
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

from replay_part_links import load_inputs
from collab_backend import Backend
from collab_surface_correspondence import surface_correspondences
from object_truth import ObjectTruth
from score_entities import classify,surface_votes,POLICY


class GeometryBackend(Backend):
    # Entity linking doesn't feed pose estimation. Avoid its independent CPU
    # expense and skip serializing status on each replayed keyframe.
    def _update_entities(self):pass
    def snapshot(self):return {}


def run(path):
    src,frames,_=load_inputs(path);by_id={f['id']:f for f in frames}
    truth=json.loads((path/'probe-keyframe-truth.json').read_bytes())
    grade=json.loads((path/'scene-graph-evaluation.json').read_bytes())
    cutoff=json.loads((path/'probe-estimator-cutoff.json').read_bytes())
    if grade['cutoff_sha256']!=truth['estimator_cutoff_sha256']:raise ValueError('Wrong return sample')
    targets=grade['atrium_revisit']['targets'];watch={f for v in targets.values() for s in v['by_source'].values() for f in (s.get('before'),s.get('after')) if f}
    geometry=GeometryBackend(cutoff['config']);selected=[];decisions={};seen=[]
    if set(cutoff['frames'])!=set(by_id):raise ValueError('Incomplete cohort')
    for fid in cutoff['frames']:  # Native insertion order, never sort inter-robot wall clocks.
        f=by_id[fid];seen.append(fid)
        allow=('robot_id','session_id','seq','stamp_ns','rgb_stamp_ns','received_monotonic','T_local_camera','T_camera_base','calibration_id',
           'feature_space_id','rgb','depth','K','global_descriptor','points_camera','colors','surfaces','part_mask_pairs','capture_dino_version','pose_quality')
        geometry.ingest({k:f[k] for k in allow if k in f})
        if fid not in watch:continue
        hist=[by_id[k] for k in geometry.keyframes];ps={k:s['T_world_submap']@g['T_submap_camera'] for k,g in geometry.keyframes.items() if (s:=geometry.submaps[g['submap_id']])['aligned']}
        sessions={r:geometry.sessions[k]['session_id'] for r,k in geometry.robots.items()}
        out=surface_correspondences(hist,ps,sessions,factors=geometry.constraints.values(),excluded=geometry.entity_exclusions)
        selected.append(dict(capture=fid,received_at=len(seen),retained=len(hist),all_historical=set(ps)<=set(seen),
                         confirmed_poses=len(ps),accepted_cross_rover_loops=sum(e.get('kind')=='loop' and e.get('active',False) for e in geometry.constraints.values()),
                         patch_ids=len(out['relations']),this_capture_retained=fid in geometry.keyframes))
        rows=[]
        for p in out['relations']:
            for w in p['witnesses']:
                if fid in w['frames']:
                    i=w['frames'].index(fid);rows.append((p['id'],p['endpoints'][i]['segment_id'],w['support_indices'][i]))
            rows.extend((p['id'],o['segment_id'],o['support_indices']) for o in p['reobservations'] if o['frame']==fid)
        decisions[fid]=rows
        if len(decisions)==len(watch):break
    # Judge source points only after all predictions have been frozen.
    scene=ObjectTruth.from_sdf(path/'world/crossmaps_lab.sdf',physical_surfaces=True)
    named=defaultdict(lambda:defaultdict(set));views={};all_names=defaultdict(set)
    for fid,rows in decisions.items():
        f=by_id[fid];gt=truth['frames'][fid]
        if gt['stamp_ns']!=f['stamp_ns'] or gt['robot']!=f['robot_id']:raise ValueError('Wrong optical sample')
        labs=scene.label(f['depth'],f['K'],np.asarray(gt['T_world_camera']),stride=POLICY['stride'])
        for pid,sid,indices in rows:
            s,=[s for s in f['surfaces'] if str(s['local_id'])==sid]
            p=np.asarray(s['points_camera'])[indices]
            n=classify(surface_votes(p,f['depth'],f['K'],labs,scene.instances,POLICY['stride']),len(p))[0]
            if n is not None:
                named[fid][n].add(pid);all_names[pid].add(n)
    for n,v in targets.items():
        vws={r:{t:sorted(named[fid][n]) for t in ('before','after') if (fid:=b.get(t))} for r,b in v['by_source'].items()}
        bilateral=all(set(w)=={'before','after'} for w in vws.values())
        together=set.intersection(*(set(x) for w in vws.values() for x in w.values())) if bilateral else set()
        views[n]=dict(eligible=bilateral,views=vws,same_id_on_all_four=sorted(together))
    return dict(run=path.name,cutoff=truth['estimator_cutoff_sha256'],scope='chronological retained-camera replay, new pose estimates, not actual prior live decisions',
                captures=selected,targets=views,wrong_ids_at_test_captures={p:sorted(names) for p,names in all_names.items() if len(names)>1})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args();text=json.dumps(run(a.run.resolve()),allow_nan=False,indent=2)
    if a.output:
        with a.output.open('x') as f:f.write(text+'\n')
    else:print(text)

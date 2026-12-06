"""Audit only the 6 cm reciprocal contacts that actually confirmed part links.

The independent oracle runs after matching and never supplies a world pose or
an instance name to it. Output is per certificate capture pair. Correlated
observations of e.g. a parked tank are not independent trials.
"""
import argparse
import json
from pathlib import Path
import numpy as np

from replay_part_links import load_inputs
from collab_part_links import match_parts
from collab_geometry import transform, voxel_sample
from score_entities import POLICY, classify, surface_votes


def certificate_rays(pair, by_id, b):
    sides=[]
    for fid,sid in zip(pair['frames'],pair['local_ids']):
        f=by_id[fid]
        [s]=[s for s in f['surfaces'] if str(s['local_id'])==sid]
        sub=b.submaps[f['submap_id']]
        rel=f.get('T_submap_camera')
        if rel is None:rel=np.linalg.inv(sub['T_local_submap'])@f['T_local_camera']
        p=voxel_sample(s['points_camera'],size=.03,limit=112)[0]
        sides.append((f,p,transform(p,sub['T_world_submap']@rel).astype(np.float32)))
    d=sides[0][2][:,None,:]-sides[1][2][None,:,:]
    sq=np.einsum('ijk,ijk->ij',d,d)
    selected=[p[sq.min(axis=axis)<.06**2] for (f,p,_),axis in zip(sides,(1,0))]
    if list(map(len,selected))!=pair['hits']:
        raise ValueError('Stored witness disagrees with reconstructed retained contact points')
    return [(sides[i][0],p) for i,p in enumerate(selected)]


def audit(sim_dir,inspect_ids=()):
    from object_truth import ObjectTruth
    b,frames,ids=load_inputs(sim_dir)
    edges=match_parts(b,frames,ids,mode='anchor')
    by_id={f['id']:f for f in frames}
    scene=ObjectTruth.from_sdf(sim_dir/'world'/'crossmaps_lab.sdf')
    truth=json.loads((sim_dir/'probe-keyframe-truth.json').read_bytes())
    assert truth['run_id']==sim_dir.name
    labels={}; out=[]
    for e in edges:
        if inspect_ids:
            if e['id'] not in inspect_ids:continue
            observed=e['witness_parts']
        elif not e['active']:
            continue
        elif e['anchor_certificate']:
            cert=e['anchor_certificate']
            observed=[w for w in e['witness_parts'] if w['frames'] in cert['frames'] and w['local_ids']==cert['local_ids']]
        else:
            observed=e['witness_parts'][:2]
        records=[]
        for w in observed:
            rows=[]
            for f,p in certificate_rays(w,by_id,b):
                fid=f['id']; stride=POLICY['stride']
                if fid not in labels:
                    gt=truth['frames'][fid]
                    if gt['robot']!=f['robot_id'] or gt['stamp_ns']!=f['stamp_ns']:
                        raise ValueError('Capture time/source mismatch')
                    labels[fid]=scene.label(f['depth'],f['K'],np.asarray(gt['T_world_camera']),stride=stride)
                votes=surface_votes(p,f['depth'],f['K'],labels[fid],scene.instances,stride)
                name,kind=classify(votes,len(p))
                rows.append(dict(source=f['robot_id'],seq=f['seq'],contact_points=len(p),known_points=sum(votes.values()),
                                 classification=kind,name=name,votes=dict(votes.most_common())))
            records.append(dict(frames=w['frames'],local_segments=w['local_ids'],sides=rows))
        out.append(dict(edge=e['id'],reason=e['reason'],certificate=records))
    return {'run':sim_dir.name,('specified_candidates' if inspect_ids else 'accepted_part_certificates'):out}


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--inspect-id',action='append',default=[],help='Instead audit all retained witness pairs for this one pending or active edge')
    args=p.parse_args()
    for path in args.runs:
        print(json.dumps(audit(path,args.inspect_id),allow_nan=False),flush=True)

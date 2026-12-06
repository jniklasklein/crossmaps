"""How much of each 3-D target reached the patch matcher on the independent return views?

Diagnostic only. Run after capture/pose and visibility cutoffs are frozen. A low
number of named samples is not proof of absence: the conservative ray grader
also abstains on depth edges or unmodeled surfaces.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from replay_part_links import load_inputs
from collab_surface_correspondence import _observations
from object_truth import ObjectTruth
from score_atrium_revisit import TARGETS
from score_entities import POLICY, classify, surface_votes


def summarize(votes, npoints, name):
    """Count only independently supported target points; unscored are not negatives."""
    rows = [(v[name], classify(v, size)[0], size - sum(v.values()))
            for v, size in zip(votes, npoints)]
    return dict(surfaces=len(rows), named_majority_surfaces=sum(n==name for _,n,_ in rows),
                max_named_points_on_one_surface=max((v for v,_,_ in rows), default=0),
                unknown_samples=sum(u for _,_,u in rows))


def max_contacts(source_parts, peer_parts, transform):
    """Most mutually nearest named samples within 3.2 cm in ONE segment pair.

    This omits color, DINO, area, competition and repeat gates on purpose. It
    describes the physical evidence in these views, never issues a shared ID.
    """
    best=0
    for a in source_parts:
        xyz=a@transform[:3,:3].T+transform[:3,3]
        if len(xyz)<=best:continue
        for b in peer_parts:
            if len(b)<=best:continue
            delta=xyz[:,None,:]-b[None,:,:]
            d2=np.einsum('ijk,ijk->ij',delta,delta); nearest=d2.argmin(1)
            count=((d2.argmin(0)[nearest]==np.arange(len(xyz))) &
                   (d2[np.arange(len(xyz)),nearest]<.032**2)).sum()
            best=max(best,int(count))
    return best


def run(path):
    gt=json.loads((path/'probe-keyframe-truth.json').read_bytes())
    graph=json.loads((path/'scene-graph-evaluation.json').read_bytes())
    if (gt.get('run_id')!=path.name or graph.get('run_id')!=path.name or
            graph['cutoff_sha256']!=gt.get('estimator_cutoff_sha256') or not gt.get('estimator_cutoff_sha256')):
        raise ValueError('Missing or mismatched frozen geometry')
    backend,frames,_=load_inputs(path); by_id={f['id']:f for f in frames}
    poses={f['id']:p['T_world_submap']@f['T_submap_camera'] for f in frames
           if (p:=backend.submaps[f['submap_id']])['aligned']}
    scene=ObjectTruth.from_sdf(path/'world/crossmaps_lab.sdf',physical_surfaces=True)
    cases=graph['atrium_revisit']['targets']
    if set(cases)!=set(TARGETS):raise ValueError('Different fixture set')
    cache={}; result={}
    for name in TARGETS:
        fixture=cases[name]
        out={}
        for robot, row in fixture['by_source'].items():
            out[robot]={}
            if not row['qualified']:continue
            for key in ('before','after'):
                fid=row[key];f=by_id[fid];g=gt['frames'][fid]
                if f['robot_id']!=robot or g['robot']!=robot or f['stamp_ns']!=g['stamp_ns']:
                    raise ValueError('Mismatched capture')
                if fid not in cache:
                    stride=POLICY['stride']
                    # Select inputs before reading GT; observations may include
                    # mixed or unowned regions. No acceptance logic or threshold is changed.
                    pts={'raw_saved':[s['points_camera'] for s in f['surfaces'] if str(s['local_id']).isdigit()],
                         'prepared_for_matching':[o['p'] for o in _observations(f)]}
                    labs=scene.label(f['depth'],f['K'],np.asarray(g['T_world_camera']),stride=stride)
                    tables={k:([surface_votes(p,f['depth'],f['K'],labs,scene.instances,stride) for p in rows],
                               [len(p) for p in rows]) for k,rows in pts.items()}
                    # Retain only identifiable samples (unknown is not "wrong").
                    named={}
                    for segment in pts['prepared_for_matching']:
                        ls=[next(iter(surface_votes(p[None,:],f['depth'],f['K'],labs,scene.instances,stride)),None)
                            for p in segment]
                        for n in set(ls)&set(TARGETS):
                            named.setdefault(n,[]).append(segment[np.array([s==n for s in ls])])
                    cache[fid]=(labs,tables,named)
                labs,tables,_=cache[fid]
                number=next(i for i,n in scene.instances.items() if n==name)
                out[robot][key]=dict(frame=fid, known_target_grid_samples=int((labs==number).sum()),
                                      **{k:summarize(v,ns,name) for k,(v,ns) in tables.items()})
        matched={}
        if fixture['qualified_both'] and len(out)==2:
            left,right=sorted(out)
            for key in ('before','after'):
                a,b=(out[r][key]['frame'] for r in (left,right))
                pa,pb=cache[a][2].get(name,[]),cache[b][2].get(name,[])
                truth_poses=[np.array(gt['frames'][k]['T_world_camera']) for k in (a,b)]
                matched[key]=dict(
                    frozen_estimated_pose=max_contacts(pa,pb,np.linalg.inv(poses[b])@poses[a]) if a in poses and b in poses else None,
                    oracle_pose_diagnostic_only=max_contacts(pa,pb,np.linalg.inv(truth_poses[1])@truth_poses[0]))
        result[name]=dict(qualified_both=fixture['qualified_both'],by_source=out,
                          most_reciprocal_named_contacts_one_rover_pair=matched)
    return dict(run=path.name,cutoff=gt['estimator_cutoff_sha256'],stride=POLICY['stride'],
                scope='Independent fixed visibility samples; support available at these views, not recognition accuracy or proof of absence. Contact counts use only truth-adjudicated samples of the target for diagnosis, <=3.2 cm, one raw segment on either side, no color/appearance or corroboration checks. The matcher never consumes these numbers. Unknown samples count all unadjudicated surfaces in this frame.',
                targets=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    args=p.parse_args();raw=json.dumps(run(args.run.resolve()),indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as f:f.write(raw)
    else:print(raw,end='')

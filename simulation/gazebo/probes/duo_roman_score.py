"""E12: post-decision audit of the densified ROMAN clips.

Blind DINO and metric-ORB orders are sealed before opening either reference.
An extra, explicitly *oracle* check diagnoses the verifier on every pair with
>=25% reciprocal visible depth. It must not be used by a decision arm. Pairs
below that proxy threshold were NOT exhaustively verified in this experiment.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import s3e_replay as e9
import transfer_score as e10
from s3e_replay import ev


def preflight(frames, baseline, dino, screen):
    inputs = {f['id']:f['input_sha256'] for f in frames}
    code = e9.policy()
    for packet, name in ((dino,'duo_roman_probe'), (screen,'duo_roman')):
        if (packet['code']!=code or packet['inputs']!=inputs
                or packet['generator']!=ev.sha(Path(__file__).with_name(name+'.py'))):
            raise ValueError('Different captures, generators or gates')
    embedded = {f['input_sha256'] for f in baseline['inputs'].values()}
    if (baseline['code']!=code or not embedded<=set(inputs.values())
            or dino['control']['matched']!=len(embedded)):
        raise ValueError('Densification must preserve control captures and policy')
    schedules = {k:list(map(tuple,v)) for k,v in dino['arms'].items()}
    schedules['metric_orb'] = [tuple(row['pair']) for row in screen['pairs']]
    possible = {(a['id'],b['id']) for a,b in ev.all_pairs(frames)}
    fits = {tuple(row['pair']):dict(row,ok=True) for row in dino['fits']}
    measurements = {}
    for key,pairs in schedules.items():
        if len(set(pairs)&possible)!=len(pairs):
            raise ValueError('Repeated, same-robot, or noncausal check')
        if key=='metric_orb':
            diagnostics = screen['diagnostics']
            evidence = {tuple(row['pair']):row for row in screen['pairs']}
        else:
            diagnostics = dino['diagnostics'][key]
            evidence = {p:fits.get(p,dict(ok=False)) for p in pairs}
        if (diagnostics['checks']!=len(pairs)
                or diagnostics['verified']!=sum(bool(v['ok']) for v in evidence.values())):
            raise ValueError('Inconsistent measurement counts')
        measurements[key] = evidence
    return measurements


def coverage(frames, reference, clouds):
    if set(reference)!={f['id'] for f in frames}:
        raise ValueError('Reference inventory mismatch')
    poses = {k:ev.rigid(v) if v is not None else None for k,v in reference.items()}
    truth,visible = {},{}
    near = []
    for a,b in ev.all_pairs(frames):
        q,t = key = a['id'],b['id']
        A,B = poses[q],poses[t]
        if A is None or B is None:
            truth[key] = None
            continue
        T = truth[key] = np.linalg.inv(B) @ A
        if np.linalg.norm(T[:3,3])<4.:
            near.append(np.degrees(np.arccos(np.clip(T[2,2],-1.,1.))))
        fraction = min(ev.geometry._visible_depth_score(clouds[q],T,b)['overlap'],
                       ev.geometry._visible_depth_score(clouds[t],np.linalg.inv(T),a)['overlap'])
        if fraction>=ev.SCORING['min_directional_fraction']:
            visible[key] = fraction
    report = dict(associated=sum(v is not None for v in poses.values()),
                  possible=len(truth),with_reference=sum(v is not None for v in truth.values()),
                  under_4m=len(near),median_optical_axis_deg_under_4m=np.median(near) if near else None,
                  overlap=len(visible),overlap_queries=len({q for q,t in visible}),
                  local=e10.local_control(frames,poses))
    return report,truth,visible


def evaluate(rows,truth,visible):
    scores = {p:e10.label(row,truth[p]) for p,row in rows.items()}
    return dict(**e10.summarize(list(scores.values())),
                with_reference=sum(truth[p] is not None for p in rows),
                retrieved_overlap=len(rows.keys() & visible.keys()),
                retrieved_overlap_queries=len({q for q,t in rows.keys() & visible.keys()}),
                scored_fits=[dict(pair=p,**v) for p,v in scores.items() if v['outcome']!='rejected'])


def audit(folder, baseline, dino, screen, out, workers):
    if out.exists():
        raise FileExistsError(out)
    paths = (baseline,dino,screen)
    packet,probe,orb = (json.loads(p.read_bytes()) for p in paths)
    frames = e9.load(folder,features=False)
    arms = preflight(frames,packet,probe,orb)
    manifest = json.loads((folder/'adapter.json').read_bytes())
    clouds = {f['id']:ev.geometry.depth_points(
        f['depth'],f['K'],stride=ev.SCORING['ray_stride'])[0] for f in frames}
    ids = {f['id']:i for i,f in enumerate(frames)}
    scored = {}
    with ev.worker_settings(len(frames)):
        for name,reference in e10.references(folder,manifest):
            result,truth,visible = coverage(frames,reference,clouds)
            result['arms'] = {k:evaluate(v,truth,visible) for k,v in arms.items()}
            # This diagnostic is allowed to see the list of overlap pairs,
            # NOT the relative poses and not until both blind runs are sealed.
            indices = [(ids[q],ids[t]) for q,t in visible]
            raw = e9.verify(frames,indices,workers)
            oracle = dict(zip(visible,raw.values(),strict=True))
            result['oracle_only'] = dict(
                **evaluate(oracle,truth,visible),
                rejected_stage=e9.diagnostics(raw,raw)['rejected_stage'],
                max_overlap=max(visible.values(),default=None),
                max_depth_correspondences=max((r.get('depth_correspondences',0)
                                                for r in raw.values()),default=None),
                max_ransac_inliers=max((r.get('ransac_inliers',0) for r in raw.values()),default=None))
            print(name,result,flush=True)
            scored[name] = result
    digest = dict(zip(('baseline','dino','metric_orb'),map(ev.sha,paths)))
    digest.update(adapter=ev.sha(folder/'adapter.json'),descriptors=probe['descriptors'])
    sources = {p.name:ev.sha(p) for p in sorted(Path(__file__).parent.glob('duo_roman*.py'))}
    for name in ('transfer_score','roman_adapter'):
        sources[name+'.py'] = ev.sha(Path(__file__).with_name(name+'.py'))
    diagnostics = {**probe['diagnostics'],'metric_orb':orb['diagnostics']}
    report = dict(scope=__doc__,sha256=digest,sources=sources,
        verifier=ev.VERIFY,scoring=ev.SCORING,
        baseline=dict(views=len(packet['inputs']),local=packet['local'],
            arms={k:{i:v[i] for i in ('checks','verified','rejected_stage')}
                  for k,v in dict(**packet['results'],all_sampled=packet['all_observations']).items()}),
        dense=dict(views=len(frames),control=probe['control'],diagnostics=diagnostics,
                   references=scored))
    with out.open('x') as stream:
        json.dump(ev.plain(report),stream,allow_nan=False,indent=2)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','baseline','dino','screen','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--workers',type=int,default=3)
    audit(**vars(parser.parse_args()))

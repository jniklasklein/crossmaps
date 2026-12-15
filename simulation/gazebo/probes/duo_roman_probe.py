"""E12: native E10 geometric bottleneck on the denser, nested ROMAN stream.

The full mapper is not needed for this diagnostic: no blind RGB-D fit means
no scene guard, request or link can fire. Never count a fit here as a link.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import s3e_replay as e9
from s3e_replay import ev, sparse, e8


def schedules(frames):
    selected, selection = e9.survey(frames)
    visits = sparse.clusters(selected)
    full = ev.jobs(selected)
    ids = {f['id']:i for i,f in enumerate(selected)}
    order = {(ids[q],ids[t]):i for i,(q,t) in enumerate(full)}
    cold = [(selected[q]['id'],selected[t]['id']) for q,t in e8.cold_start(
            order,[f['robot_id'] for f in selected],visits)]
    return dict(full=full,cold=cold,all_sampled=ev.jobs(frames)),selection


def run(folder, descriptors, out, workers):
    if out.exists():
        raise FileExistsError(out)
    code = e9.policy()
    frames = e9.load(folder,features=False)
    with np.load(descriptors,allow_pickle=False) as data:
        if data['ids'].tolist()!=[f['id'] for f in frames] or (
                data['inputs'].tolist()!=[f['input_sha256'] for f in frames]):
            raise ValueError('Different captures')
        for f,vec in zip(frames,data['global_descriptors'],strict=True):
            f.update(global_descriptor=vec,feature_space_id='dinov2_vits14')
        control = dict(matched=data['matched'].item(),worst=data['worst'].item())
    arms,selection = schedules(frames)
    ids = {f['id']:i for i,f in enumerate(frames)}
    pairs = list(dict.fromkeys(arms['full']+arms['all_sampled']))
    print({k:len(v) for k,v in arms.items()}, flush=True)
    with ev.worker_settings(len(frames)):
        raw = e9.verify(frames,[(ids[q],ids[t]) for q,t in pairs],workers)
        grid = {p:raw[ids[p[0]],ids[p[1]]] for p in pairs}
        diagnostics = {k:e9.diagnostics(grid,v) for k,v in arms.items()}
        print(diagnostics,flush=True)
        local = e9.verify(frames,e9.adjacent(frames),workers)
        diagnostics['adjacent'] = e9.diagnostics(local,local)
    if e9.policy()!=code:
        raise ValueError('Changed frozen gates')
    report = dict(code=code,generator=ev.sha(Path(__file__)),control=control,
                  inputs={f['id']:f['input_sha256'] for f in frames},
                  descriptors=ev.sha(descriptors),selection=selection,
                  arms=arms,diagnostics=diagnostics,
                  fits=[dict(pair=p,T_target_source=fit['T_target_source'])
                        for p,fit in grid.items() if fit['ok']])
    print(diagnostics['adjacent'],flush=True)
    with out.open('x') as stream:
        json.dump(ev.plain(report),stream,allow_nan=False,separators=(',',':'))
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','descriptors','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--workers',type=int,default=3)
    run(**vars(parser.parse_args()))

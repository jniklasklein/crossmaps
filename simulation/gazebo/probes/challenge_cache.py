"""Cache label-free E9 verification, corroboration and guard results for E11.

No new pair is added to the retrieval schedule by this cache. All arms use
the same images, rejected checks, successful fits and native distinct-view
decisions. A hash binds each cache to the observations and ordered checks.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

import s3e_replay as e9
from s3e_replay import ev, sparse
from transfer_score import bind


def encode(data):
    return json.dumps(ev.plain(data), sort_keys=True, allow_nan=False, separators=(',',':'))


def digest(frames, order):
    h = hashlib.sha256()
    for f in frames:
        h.update(encode([f['id'],f['robot_id'],f['source_id'],f['stamp_ns']]).encode())
        for data in (f['rgb'], f['depth'], f['K'], f['T_local_camera'], f['global_descriptor']):
            a = np.ascontiguousarray(data)
            h.update(str((a.shape,a.dtype)).encode())
            h.update(a)
        for surface in f['surfaces']:
            h.update(encode([surface.get(k) for k in ('entity_id','quality','recognition_only')]).encode())
            for key in ('points_camera','dino','clip'):
                if surface.get(key) is not None:
                    h.update(np.ascontiguousarray(surface[key]).tobytes())
    h.update(encode(list(order.items())).encode())
    return h.hexdigest()


def freeze(frames, grid, order):
    scheduled = {p:grid[p] for p in order}
    if list(order.values()) != list(range(len(order))):
        raise ValueError('Expected consecutive ranks in check order')
    if any(not (0 <= t < q < len(frames)) or frames[q]['robot_id']==frames[t]['robot_id']
           for q,t in order):
        raise ValueError('Expected later-to-earlier cross-agent checks')
    records,edges,veto = e9.certificates(frames,scheduled)
    return dict(binding=digest(frames,order), order=list(order),
                records=records, veto=list(veto.items()),
                poses=[(p,fit['T_target_source']) for p,fit in scheduled.items() if fit['ok']])


def thaw(frames, bank):
    order = {tuple(p):i for i,p in enumerate(bank['order'])}
    if bank['binding'] != digest(frames,order):
        raise ValueError('Different captures, features, poses or schedule')
    records = [(tuple(indices),ev.rigid(T),list(veto)) for indices,T,veto in bank['records']]
    robots = [e9.FLEET.index(f['robot_id']) for f in frames]
    edges = [sparse.Edge(robots[ids[2]],robots[ids[3]],ids,T) for ids,T,_ in records]
    return (order, records, edges,
            {tuple(p):row for p,row in bank['veto']},
            {tuple(p):ev.rigid(T) for p,T in bank['poses']})


def recordings(folder, saved, out, workers=5):
    packet = json.loads((saved/'replay.json').read_bytes())
    views,selection = e9.survey(bind(folder,packet))
    idx = {f['id']:i for i,f in enumerate(views)}
    order = {(idx[q],idx[t]):n for n,(q,t) in enumerate(ev.jobs(views))}
    baseline = packet['results']['full']
    if selection != packet['selection'] or list(order) != list(map(tuple,baseline['order'])):
        raise ValueError('E10 schedule changed')
    with ev.worker_settings(len(views)):
        grid = e9.verify(views,order,workers)
        print('Checks',len(grid),'fits',sum(bool(row['ok']) for row in grid.values()),flush=True)
        for row in packet['fits']:
            p = tuple(row['pair'])
            if p in order and (row['ok'] != grid[p]['ok'] or
                    row['ok'] and not np.allclose(row['T_target_source'],
                                                grid[p]['T_target_source'],rtol=0,atol=1e-8)):
                raise ValueError('Did not reproduce E10: '+str(p))
        bank = freeze(views,grid,order)
    counts = {name:len(rows) for name,rows in sparse.filter_records(bank['records'],order).items()}
    if counts != baseline['certificates']:
        raise ValueError('E10 confirmations changed')
    bank.update(code=e9.policy(), replay_sha256=ev.sha(saved/'replay.json'))
    with out.open('x') as stream:
        stream.write(encode(bank)+'\n')
    print(counts)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','saved','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--workers',type=int,default=5)
    recordings(**vars(parser.parse_args()))

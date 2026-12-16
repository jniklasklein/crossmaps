"""E19 follow-up: test new graph proposals on context from the same radius."""
import argparse
import json
from pathlib import Path

import numpy as np
from full_rescue import Bank
from graph_proposal19 import local_graphs
from graph_rules19 import models,quality,transform
from graph_structure19 import _depth,_nodes,_assess
from paired_metrics import gravity


def height_graphs(bank,job,cache):
    raw = _depth(job,cache)
    graphs,_ = local_graphs(bank,job,30)
    masked = dict(zip(bank.centres,graphs))
    for name,run in bank.runs.items():
        xyz = raw[name+'_xyz']
        times = np.asarray(run['stamps'])[raw[name+'_index']]
        for centre in run['centres']:
            key = centre['key']
            pose = gravity(centre['body'])
            lo,hi = times.searchsorted([centre['t']-150*10**9,centre['t']+150*10**9+1])
            local = (xyz[lo:hi]-pose[:3,3])@pose[:3,:3]
            yield key,_nodes(local,[dict(xy=p[:2]) for p in masked[key]],30)


def predict(job,folder,depth_cache,out):
    bank = Bank(job)
    graphs = dict(height_graphs(bank,job,depth_cache))
    rows,_ = models(folder,bank,'flat')
    ids,decisions = [],[]
    for i,r in rows.items():
        if quality(r):
            a,b = bank.keys[i]
            outcome = _assess(graphs[a],graphs[b],transform(r))
            ids.append(i)
            decisions.append(outcome['ok'])
    with out.open('xb') as f:
        np.savez_compressed(f,hashes=json.dumps(bank.hashes),indices=ids,flags=decisions)
    print(sum(decisions),'of',len(ids))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','folder','depth_cache','out'):
        p.add_argument(key,type=Path)
    predict(**vars(p.parse_args()))

"""E19. Blind registration by edges of broader local street graphs.

Coordinates x/y are the upright track centres. Relative z is estimated from
camera motion at the track's anchor, a street elevation proxy, NOT a measured
object centroid. No headings or global reference poses enter the search.
"""
import argparse
import ctypes
import json
from pathlib import Path
import numpy as np

from full_dense import _Drive
from full_rescue import Bank
from mv_roman_graph import decode
from paired_metrics import gravity


def local_graphs(bank, job, radius):
    records, owners = [], []
    for name, run in bank.runs.items():
        tracks = decode((job/'data'/name/'tracks.bin').read_bytes())['objects']
        motion = _Drive(job/'raw',job/'data',name)
        stamps = np.array(run['stamps'])
        ordered = sorted(range(len(tracks)),key=lambda i:-len(tracks[i]['ids']))
        anchors = [min(t['ids'],key=lambda j:np.linalg.norm(motion.poses[j,:2,3]-t['xy']))
                   for t in tracks]
        nodes = np.array([[*t['xy'], motion.poses[i,2,3],t['width'],t['height']]
                          for i,t in zip(anchors,tracks)],dtype=float).reshape(-1,5)
        times = stamps[anchors]
        for c in run['centres']:
            pose = gravity(c['body'])
            xyz = (nodes[:,:3]-pose[:3,3]) @ pose[:3,:3]
            distances = np.linalg.norm(xyz,axis=1)
            keep = (distances<radius) & (np.abs(times-c['t'])<=150*10**9)
            # Collapse repeated tracks before matching, strongest support first.
            idx = []
            for i in ordered:
                if keep[i] and all(np.sum((xyz[i,:2]-xyz[j,:2])**2)>=.75**2 for j in idx):
                    idx.append(i)
            idx = sorted(idx,key=distances.__getitem__)[:40]
            records.append(np.column_stack((xyz[idx],nodes[idx,3:])))
            owners.append(idx)
    return records,owners


def align(lib, graphs, pairs, elevation):
    if any(len(g)>40 or g.shape[1:]!=(5,) or not np.isfinite(g).all() for g in graphs):
        raise ValueError('Bad node table')
    nodes = np.zeros((len(graphs),40,5))
    for i,g in enumerate(graphs):
        nodes[i,:len(g)] = g
    counts = np.asarray(list(map(len,graphs)),np.int32)
    pairs = np.ascontiguousarray(pairs,dtype=np.int32).reshape(-1,2)
    result = np.zeros((len(pairs),51))
    func = ctypes.CDLL(str(lib.resolve())).align_graphs
    array = np.ctypeslib.ndpointer
    func.argtypes = [ctypes.c_int,array(np.float64),array(np.int32),ctypes.c_int,
                     array(np.int32),ctypes.c_int,array(np.float64)]
    if func(len(nodes),nodes,counts,len(pairs),pairs,int(elevation),result):
        raise ValueError('Invalid graph or pair')
    return result


def predict(job,lib,out,radius,elevation,untyped=False):
    bank = Bank(job)
    graphs, owners = local_graphs(bank,job,radius)
    if untyped:
        for g in graphs:
            g[:,3:] = 0.
    index = {k:i for i,k in enumerate(bank.centres)}
    pairs = [(index[a],index[b]) for a,b in bank.keys]
    result = align(lib,graphs,pairs,elevation)
    ids = np.full((len(graphs),40),-1,dtype=np.int32)
    for i,idx in enumerate(owners):
        ids[i,:len(idx)] = idx
    ok = result[:,5]>=4
    with out.open('xb') as f:
        np.savez_compressed(f, hashes=json.dumps(bank.hashes), ids=ids, radius=radius,
                            elevation=elevation, **({'untyped': True} if untyped else {}),
                            rows=np.flatnonzero(ok), models=result[ok])
    print(radius,elevation,ok.sum(), 'candidates')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','lib','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--radius',type=int,choices=[15,30],default=30)
    p.add_argument('--elevation',action='store_true')
    p.add_argument('--untyped',action='store_true')
    predict(**vars(p.parse_args()))

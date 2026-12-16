"""E20: can texture propose a pose without five shared upright tracks?

An inverted index expands reciprocal feature pairs into submap pairs. This
uses no supplied-pair list. RANSAC-free metric edge consensus uses just
off-vertex texture; landmarks test the winner but never alter its pose.
"""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from full_data import file_hash
from full_rescue import Bank
from graph_proposal19 import local_graphs
from graph_texture20 import consensus
from paired_metrics import gravity
from paired_prepare import ORDER
from scene_witness import _load, _spaced


def submaps(run, points, index, vertices, radius=30):
    times = np.asarray(run['stamps'])[index]
    out = []
    centres = run['centres']
    for j,c in enumerate(centres):
        L = gravity(c['body'])
        if radius == 15:
            left = centres[j-1]['t'] - 50*10**9 if j else -np.inf
            right = centres[j+1]['t'] + 50*10**9 if j+1<len(centres) else np.inf
            lo,hi = times.searchsorted(left),times.searchsorted(right,side='right')
        else:
            lo,hi = times.searchsorted([c['t']-150*10**9,c['t']+150*10**9+1])
        xyz = (points[lo:hi]-L[:3,3]) @ L[:3,:3]
        mask = np.sum(xyz**2,axis=1)<radius**2
        if len(vertices[c['key']]):
            tree = cKDTree(vertices[c['key']][:,:2])
            mask &= tree.query(xyz[:,:2],distance_upper_bound=.6)[0]>=.6
        out.append((c['key'], np.flatnonzero(mask)+lo, L))
    return out


def upright_check(a,b,T):
    """Count reciprocal dimension-compatible columns, spread along the street."""
    if min(len(a),len(b)) < 2:
        return 0,0.
    aligned = b[:,:2] @ T[:2,:2].T + T[:2,3]
    distance = np.linalg.norm(a[:,None,:2]-aligned,axis=-1)
    w,h = abs(a[:,None,3:]-b[:,3:]).transpose(2,0,1)
    distance[(w>=.22)|(h>=.45)] = np.inf
    ids = np.arange(len(a))
    match = distance.argmin(axis=1)
    ids = ids[(distance.argmin(axis=0)[match]==ids) & (distance[ids,match]<=.35)]
    x = a[ids,:2]
    return len(ids), float(np.linalg.norm(x[:,None]-x,axis=-1).max(initial=0))


def propose(a,b,i,j,similarity):
    # A and B have been independently transformed to local gravity frames.
    good = np.flatnonzero(abs(a[:,2]-b[:,2])<=.75)
    if len(good)<4:
        return None
    ids = good[_spaced(a[good],b[good],similarity[good])]
    if len(ids)<4:
        return None
    model = consensus(b[ids],a[ids])
    if model is None:
        return None
    r,t,inliers,rival = model
    keep = ids[inliers]
    if (len(keep)<4 or len(keep)<=rival+1 or abs(t)>15.
            or min(len(np.unique(k[keep])) for k in (i,j))<2):
        return None
    if min(np.linalg.norm(x[keep,None,:2]-x[keep,:2],axis=2).max() for x in (a,b))<4.:
        return None
    T = np.eye(4)
    T[:2,:2] = [[r.real,-r.imag],[r.imag,r.real]]
    T[:2,3] = [t.real,t.imag]
    return T,keep,rival


def predict(job, anchors, corners, out, radius=30):
    bank = Bank(job)
    raw = _load(job, anchors)
    graph, _ = local_graphs(bank,job,radius)
    vertices = dict(zip(bank.centres,graph))
    lookup = {pair:i for i,pair in enumerate(bank.keys)}
    maps = {n:submaps(bank.runs[n],raw[n+'_xyz'],raw[n+'_index'],vertices,radius) for n in ORDER}
    poses, stats, indices, evidence = [], [], [], []
    with np.load(corners,allow_pickle=False) as data:
        if data['anchors'].item()!=file_hash(anchors):
            raise ValueError('Different descriptor bank')
        for u,v in combinations(ORDER,2):
            links = data[u+'-'+v]
            left,right = links[:,:2].astype(int).T
            targets = np.array([np.isin(right,iy) for _,iy,_ in maps[v]])
            for a,ix,L in maps[u]:
                possible = np.flatnonzero(np.isin(left,ix))
                subset = targets[:,possible]
                for col in np.flatnonzero(subset.sum(1)>=4):
                    b,_,R = maps[v][col]
                    pair = possible[subset[col]]
                    x,y = left[pair],right[pair]
                    p = (raw[u+'_xyz'][x]-L[:3,3]) @ L[:3,:3]
                    q = (raw[v+'_xyz'][y]-R[:3,3]) @ R[:3,:3]
                    i,j = raw[u+'_index'][x],raw[v+'_index'][y]
                    result = propose(p,q,i,j,links[pair,2])
                    if result is None:
                        continue
                    T, keep, rival = result
                    row = lookup[a,b]
                    poses.append(T)
                    stats.append((len(keep),rival,*upright_check(vertices[a],vertices[b],T)))
                    indices.append(row)
                    evidence.extend((row,int(l),int(r)) for l,r in zip(i[keep],j[keep]))
            print(u,v,len(indices),flush=True)
    with out.open('xb') as f:
        np.savez_compressed(f,hashes=json.dumps(bank.hashes),corners=file_hash(corners),radius=radius,
                            indices=np.array(indices,int),poses=np.array(poses).reshape(-1,4,4),
                            stats=np.array(stats).reshape(-1,4),captures=np.array(evidence,int).reshape(-1,3))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','anchors','corners','out'):
        p.add_argument(key,type=Path)
    p.add_argument('--radius',type=int,choices=(15,30),default=30)
    predict(**vars(p.parse_args()))

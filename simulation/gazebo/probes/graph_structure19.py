"""E19: challenge a levelled layout with a separate height graph.

Submaps are offline windows, not observations available at query time.
Use local RGB-D depth and motion, never request ranks or reference poses.
A successful test keeps the original seed and does not update the pose.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time

import cv2
import numpy as np
from rosbags.typesys import Stores, get_typestore
from scipy.spatial import cKDTree

from dense_fit import points, transform
from full_dense import _Drive
from mv_roman_landmarks import fit
from paired_metrics import gravity
from paired_objects import read_run
from paired_prepare import ORDER
from scene_witness import _digest, _sample, _signature, _spaced


def _extract(drive):
    store = get_typestore(Stores.ROS1_NOETIC)
    indices = _sample(drive.poses)
    samples, owner = [], []
    for i, frame in zip(indices, drive.frames(indices, store)):
        xyz = transform(points(frame, stride=7, far=10.), drive.poses[i])
        samples.append(xyz.astype(np.float32))
        owner.append(np.full(len(xyz), i, np.int32))
    if len(samples) != len(indices):
        raise ValueError('Missing depth frames')
    print(drive.name, len(indices), 'views,', sum(map(len, samples)), 'points', flush=True)
    return np.vstack(samples), np.concatenate(owner)


def _depth(job, cache):
    signature = 'depth-structure-v1:' + _signature(job)
    drives = [_Drive(job/'raw', job/'data', n) for n in ORDER]
    names = [name+'_'+field for name in ORDER for field in ('xyz','index')]
    if cache is not None and cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            arrays = {key:data[key] for key in names}
            if (data['inputs'].item()!=signature or
                    data['digest'].item()!=_digest(signature,arrays)):
                raise ValueError('Changed depth bank')
            return arrays
    with ThreadPoolExecutor(max_workers=2) as pool:
        arrays = dict(zip(names,(v for group in pool.map(_extract,drives) for v in group)))
    if cache is not None:
        with cache.open('xb') as f:
            np.savez(f,inputs=signature,digest=_digest(signature,arrays),**arrays)
    return arrays


# A local node is a stack of occupied 40 cm height intervals in a
# 25 cm horizontal cell.  Omit ground and upper canopy. Different
# visible heights do not imply a contradiction (occlusion).
_BITS = np.array([i.bit_count() for i in range(256)],dtype=np.uint8)


class _Graph:
    def __init__(self, xy, code):
        self.xy = xy
        self.code = code
        self.tree = cKDTree(xy)


def _nodes(xyz, tracks, radius=15):
    select = ((xyz[:,2] >= -.2) & (xyz[:,2] < 3.) &
              (np.sum(xyz**2,axis=1) < radius**2))
    xyz = xyz[select]
    if tracks:
        centres = cKDTree([obj['xy'] for obj in tracks])
        xyz = xyz[centres.query(xyz[:,:2],distance_upper_bound=.6)[0] >= .6]
    side = int(8*radius)
    c = np.floor((xyz[:,:2]+radius)/.25).astype(int).clip(0,side-1)
    cell = c[:,0]*side+c[:,1]
    z = np.floor((xyz[:,2]+.2)/.4).astype(int).clip(0,7)
    counts = np.bincount(cell*8+z,minlength=side*side*8).reshape(-1,8)
    code = np.packbits(counts>=2,axis=1).ravel()
    total = counts.sum(axis=1)
    keep = np.flatnonzero((_BITS[code]>=2) & (total>=8))
    xy = np.column_stack([np.bincount(cell,weights=w)[keep]/total[keep]
                          for w in xyz[:,:2].T])
    return _Graph(xy,code[keep])


def _graphs(run, xyz, index):
    # Same offline time and space windows as E17. _extract preserves order.
    centres = run['centres']
    stamps = np.asarray(run['stamps'])[index]
    for i, c in enumerate(centres):
        left = centres[i-1]['t'] - 50*10**9 if i else -np.inf
        right = centres[i+1]['t'] + 50*10**9 if i+1<len(centres) else np.inf
        lo = stamps.searchsorted(left)
        hi = stamps.searchsorted(right,side='right')
        pose = gravity(c['body'])
        local = (xyz[lo:hi] - pose[:3,3]) @ pose[:3,:3]
        yield c['key'], _nodes(local,c['objects'])


class Structure:
    """Offline per-drive geometry only. T maps levelled source to target."""
    def __init__(self, job, cache=None):
        job = Path(job)
        raw = _depth(job, Path(cache) if cache is not None else None)
        self.graphs, self.owners = {}, {}
        for name in ORDER:
            run = read_run(job/'data',name)
            for key, graph in _graphs(run,raw[name+'_xyz'],raw[name+'_index']):
                if key in self.graphs:
                    raise ValueError('Duplicate centre')
                self.graphs[key] = graph
                self.owners[key] = name

    def assess(self,a,b,T):
        if self.owners[a]==self.owners[b]:
            raise ValueError('Cross-drive pairs only')
        T = np.asarray(T,dtype=float)
        if (T.shape != (4,4) or not np.isfinite(T).all()
                or not np.allclose(T[2:],np.eye(4)[2:])
                or not np.allclose(T[:3,:3].T @ T[:3,:3],np.eye(3))
                or np.linalg.det(T[:3,:3]) < 0):
            raise ValueError('Expected a levelled planar seed')
        return _assess(self.graphs[a],self.graphs[b],T)


def _compatible(a,b):
    common = _BITS[a & b]
    return (common>=2) & (2*common>=_BITS[a | b])


def _contrast(target, source, moved):
    """Fixed-yaw horizontal offset votes. Challenge sliding along a facade.

    A potential match votes in one 20 cm displacement bin. Count the
    central 3x3 neighbourhood against the strongest equally sized rival
    neighbourhood at least 1 m away, up to 6 m per axis. All compatible
    cells are eligible, for the identity and rival offsets alike.
    """
    dx = np.rint((target.xy[:,None,0]-moved[None,:,0])/.2)
    dy = np.rint((target.xy[:,None,1]-moved[None,:,1])/.2)
    within = (np.abs(dx)<=31) & (np.abs(dy)<=31)
    i,j = np.nonzero(within)
    good = _compatible(target.code[i],source.code[j])
    key = ((dx[within][good]+31)*63 + dy[within][good]+31).astype(int)
    hist = np.bincount(key,minlength=63*63).reshape(63,63)
    h = hist[:-2] + hist[1:-1] + hist[2:]
    votes = h[:,:-2] + h[:,1:-1] + h[:,2:]
    peak = int(votes[30,30])
    v = np.arange(-30,31)**2
    rival = int(votes[v[:,None]+v>=25].max())
    return peak,rival


def _span(x):
    # Test that the graph extends off a single line on BOTH drives.
    d = np.linalg.norm(x[:,None]-x[None,:],axis=2)
    i,j = np.unravel_index(d.argmax(),d.shape)
    edge = x[j]-x[i]
    return d.max()>=6 and np.ptp(x @ np.array([-edge[1],edge[0]])) >= 2*d.max()


def _assess(target,source,T):
    rotation,offset = T[:2,:2],T[:2,3]
    moved = source.xy @ rotation.T + offset
    dst, i = target.tree.query(moved,distance_upper_bound=.35)
    j = np.flatnonzero(np.isfinite(dst))
    if len(j)<8:
        return dict(ok=False,reason='sparse')
    back = source.tree.query((target.xy[i[j]]-offset)@rotation,distance_upper_bound=.35)[1]
    j = j[(back==j) & _compatible(target.code[i[j]],source.code[j])]
    if len(j)<8:
        return dict(ok=False,reason='profiles')
    x,y = source.xy[j],target.xy[i[j]]
    keep = _spaced(x,y,-dst[j])
    x,y = x[keep],y[keep]
    if len(x)<8 or not _span(x) or not _span(y):
        return dict(ok=False,reason='span')
    # Every selected vertex needs a majority of compatible distance edges.
    lengths = lambda p: np.linalg.norm(p[:,None]-p[None,:],axis=2)
    edges = np.abs(lengths(x)-lengths(y))<=.3
    keep = (edges.sum(axis=1)-1)*2 > len(x)-1
    x,y = x[keep],y[keep]
    if len(x)<8 or not _span(x) or not _span(y):
        return dict(ok=False,reason='edges')
    r,t = fit(x,y)
    delta = r @ rotation.T
    yaw = abs(np.rad2deg(np.arctan2(delta[1,0],delta[0,0])))
    shift = max(np.linalg.norm(t-offset),np.linalg.norm(r.T@t-rotation.T@offset))
    if shift>.18 or yaw>3:
        return dict(ok=False,reason='disagree')
    peak,rival = _contrast(target,source,moved)
    ok = 2*peak >= 3*rival
    return dict(ok=ok,reason='supported' if ok else 'ambiguous',
                nodes=len(x),peak=peak,rival=rival,shift_m=float(shift),yaw_deg=float(yaw))


def predict(job,out,cache):
    from collections import Counter
    from full_rescue import Bank
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    start = time.monotonic()
    bank = Bank(job)
    witness = Structure(job,cache)
    states, flags = Counter(), []
    for n,i in enumerate(bank.indices,1):
        a,b = bank.keys[i]
        result = witness.assess(a,b,bank.raw[i])
        states[result['reason']] += 1
        flags.append([result['ok']])
        if n%5000==0 or n==len(bank.indices):
            print(n, '/', len(bank.indices), round(time.monotonic()-start,1), states, flush=True)
    with out.open('xb') as f:
        np.savez_compressed(f,mode='structure',hashes=json.dumps(bank.hashes),indices=bank.indices,
                            flags=np.asarray(flags,dtype=bool))


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--cache',type=Path)
    predict(**vars(parser.parse_args()))

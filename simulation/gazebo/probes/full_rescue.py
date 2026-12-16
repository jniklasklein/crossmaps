"""E18: predict on every rejected layout. No labels or list of eligible pairs."""
import argparse
from itertools import combinations, product
import json
from pathlib import Path
import time

import cv2
import numpy as np

from collab_scene_context import assess
from full_blind import frames
from full_data import file_hash
from full_fusion import CONFIG, camera_pose
from paired_metrics import gravity
from paired_objects import read_run
from paired_prepare import ORDER


class Bank:
    """One canonical direction: layout[k] maps level source b into level target a."""
    def __init__(self, job):
        result = job/'results'
        self.hashes = {s:file_hash(result/s) for s in ('layout.npz','blind.json')}
        self.runs = {name:read_run(job/'data', name) for name in ORDER}
        inputs = {n:r['sha256'] for n,r in self.runs.items()}
        self.centres = {c['key']:c for r in self.runs.values() for c in r['centres']}
        groups = [[c['key'] for c in r['centres']] for r in self.runs.values()]
        self.keys = [p for a,b in combinations(groups,2) for p in product(a,b)]
        with np.load(result/'layout.npz',allow_pickle=False) as data:
            if (json.loads(data['inputs'].item())!=inputs
                    or data['keys'].tolist()!=[list(k) for k in self.keys]):
                raise ValueError('Different submaps or pair order')
            self.raw = data['pre_gate']
            self.original = data['layout_n']>0
            valid = np.isfinite(self.raw).all(axis=(1,2))
            if (not np.array_equal(valid,data['pre_gate_n']>0)
                    or not np.array_equal(self.original,np.isfinite(data['layout']).all(axis=(1,2)))
                    or not np.array_equal(self.raw[self.original], data['layout'][self.original])):
                raise ValueError('Invalid proposal archive')
            self.indices = np.flatnonzero(valid & ~self.original)
        self.blind = json.loads((result/'blind.json').read_bytes())
        if self.blind['inputs'] != inputs:
            raise ValueError('Different retrieval inputs')

    def views(self,job):
        return {f['id']:f for rows in frames(job/'data',job/'surveys',False).values() for f in rows}

    def camera(self, i):
        a,b = self.keys[i]
        return camera_pose(self.centres[a],self.centres[b],self.raw[i])


def separated(left, right, pairs):
    """Two distinct views with a metric baseline on both sides."""
    for (i,j),(u,v) in combinations(pairs,2):
        if (np.linalg.norm(left[i]-left[u])>=6.
                and np.linalg.norm(right[j]-right[v])>=6.):
            return True
    return False


class Sequence:
    """Do neighboring images recognize one another at the proposed poses?"""
    def __init__(self, bank, views):
        self.near, self.votes = {}, set()
        groups = []
        for run in bank.runs.values():
            centres = run['centres']
            keys = [c['key'] for c in centres]
            poses = np.stack([gravity(c['body']) for c in centres])
            descriptors = np.stack([views[k]['global_descriptor'] for k in keys]).astype(float)
            norms = np.linalg.norm(descriptors,axis=1,keepdims=True)
            if not np.isfinite(norms).all() or np.any(norms==0):
                raise ValueError('Missing DINO descriptor')
            groups.append((keys,descriptors/norms))
            stamps = np.array([c['t'] for c in centres])
            for i,k in enumerate(keys):
                rel = np.linalg.inv(poses[i])@poses
                inside = np.linalg.norm(rel[:,:3,3],axis=1)<15.
                if i:
                    inside &= stamps >= stamps[i-1]-50_000_000_000
                if i+1<len(keys):
                    inside &= stamps <= stamps[i+1]+50_000_000_000
                self.near[k] = ([keys[x] for x in np.flatnonzero(inside)],
                                rel[inside,:2,3], rel[inside,:2,0])
        for (left,x),(right,y) in combinations(groups,2):
            scores = x @ y.T
            a = np.argsort(-scores,axis=1,kind='stable')[:,:3]
            b = np.argsort(-scores.T,axis=1,kind='stable')[:,:3]
            self.votes.update((left[i],right[j]) for i,row in enumerate(a) for j in row if i in b[j])

    def accepts(self, a, b, pose):
        ka,x,u = self.near[a]
        kb,y,v = self.near[b]
        pairs = [(i,j) for i,k in enumerate(ka) for j,l in enumerate(kb) if (k,l) in self.votes]
        if len(pairs)<2:
            return False
        R = pose[:2,:2]
        aligned = y @ R.T + pose[:2,3]
        matches = [(i,j) for i,j in pairs if u[i] @ R @ v[j]>=np.cos(np.pi/6)
                   and np.linalg.norm(x[i]-aligned[j])<=6.]
        return separated(x,y,matches)


def predict(job, out, mode, cache=None):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    start = time.monotonic()
    bank = Bank(job)
    if mode=='views':
        views = bank.views(job)
        sequence = Sequence(bank,views)
    elif mode=='texture':
        from scene_witness import Witness
        verifier = Witness(job,cache=cache)
    elif mode=='parts':
        from scene_semantic import Semantic
        verifier = Semantic(job)
    else:
        raise ValueError(mode)
    flags = []
    for n,i in enumerate(bank.indices,1):
        a,b = bank.keys[i]
        T = bank.raw[i]
        if mode=='views':
            test = assess(views[b],views[a],bank.camera(i))
            flags.append([test['veto'],test['tested']>0,sequence.accepts(a,b,T)])
        elif mode=='texture':
            basic, strict = verifier.assess_both(a,b,T)
            # Exploratory: reuse the existing map agreement distance at
            # BOTH observing centres, not the distant odometry origin.
            close = strict['ok'] and strict['shift_m'] <= CONFIG['transform_agreement_translation']
            flags.append([basic['ok'], strict['ok'], close])
        else:
            flags.append([verifier.assess(a,b,T)['ok']])
        if n%5000==0 or n==len(bank.indices):
            print(mode, n, '/',len(bank.indices), round(time.monotonic()-start,1),'s',flush=True)
    with out.open('xb') as f:
        np.savez_compressed(f, mode=mode, hashes=json.dumps(bank.hashes), indices=bank.indices,
                            flags=np.asarray(flags,dtype=bool))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('job',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('mode',choices=('views','texture','parts'))
    p.add_argument('--cache',type=Path)
    predict(**vars(p.parse_args()))

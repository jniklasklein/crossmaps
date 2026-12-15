"""Evaluate short object graphs without using reference labels to match."""
import argparse
import json
from pathlib import Path
from hashlib import sha256
from itertools import combinations

import numpy as np

import challenge_aliases as aliases
import challenge_twins as twin
from challenge_replay import grade, references
from mv_verify import decide, local, ev
from s3e_replay import load, survey

BASE = Path(__file__).resolve().parents[1]/'baselines'
E12 = BASE/'object-guided-duo-20261215'


def cases(group,folder,extra):
    if group=='aria':
        for scene in ['room0','room1']:
            views = load(folder/scene)
            def truth(scene=scene):
                root = BASE/'object-guided-transfer-20261215'/scene
                return dict(references(folder/scene,json.loads((root/'adapter.json').read_bytes())))['reference']
            for pair in combinations(sorted({f['robot_id'] for f in views}),2):
                inputs = survey([f for f in views if f['robot_id'] in pair])[0]
                yield scene+'-'+''.join(r[-1] for r in pair),inputs,truth
    elif group=='twins':
        for name in twin.RUNS:
            path = folder/'archived-recordings'/('benchmark-'+name)/'evidence'
            views,windows,ref = twin._load(folder/name,path)
            for label,inputs in twin._slices(views,windows):
                if label!='route':
                    yield 'twin_'+name.split('-')[-1]+'_'+label,survey(inputs)[0],lambda ref=ref:ref
    elif group=='terminal':
        frames,grid = aliases.load(folder)
        ref = aliases.reference(folder,frames)
        for name,v,_,_ in aliases.cases(frames,grid):
            yield name,v,lambda ref=ref:ref
    else:
        for name,v,_,_,ref in aliases.annex_cases(folder,extra):
            yield name,v,lambda ref=ref:ref


def score(row,ref):
    for record in row['records']:
        a,b = [k[-1] for k in record['ids']]
        T = np.array(record['T'])
        fit = dict(ok=True,T_target_source=T)
        grader = twin.grade if isinstance(ref,twin.Reference) else grade
        record['outcome'] = grader(ref,a,b,fit)
        if ref[a] is not None and ref[b] is not None:
            record['error'] = ev.error(T,np.linalg.inv(ev.rigid(ref[b])) @ ev.rigid(ref[a]))


def cache_key(frames):
    digest = sha256()
    for f in frames:
        digest.update(json.dumps([f['source_id'],f['id'],f['stamp_ns']]).encode())
        for field in ('K','T_local_camera','rgb','depth'):
            digest.update(np.ascontiguousarray(f[field]))
        for s in f['surfaces']:
            for field in ('points_camera','dino','capture_dino','recognition_only'):
                if s.get(field) is not None:
                    digest.update(np.ascontiguousarray(s[field]))
    return digest.hexdigest()


def run(group,folder,out,extra=None):
    if out.exists():
        raise FileExistsError(out)
    control = json.loads((E12/(group+'.json')).read_bytes())['cases']
    cache = {}
    report = {}
    for name,v,truth in cases(group,folder,extra):
        baseline = control[name]
        if baseline['order']!=[f['id'] for f in v]:
            raise ValueError('Different schedule')
        submaps = []
        with ev.worker_settings(len(v)):
            for robot in sorted({f['robot_id'] for f in v}):
                frames = [f for f in v if f['robot_id']==robot]
                key = cache_key(frames)
                if key not in cache:
                    cache[key] = local(frames)
                submaps.append(cache[key])
            checks = {}
            row = decide(*submaps,baseline['results']['early4']['bytes'],checks)
            cold = decide(*submaps,baseline['results']['first']['bytes'],checks)
        score(row,truth())
        score(cold,truth())
        row['cold'] = cold
        report[name] = row
        if row['records'] or group in ('aria','twins'):
            print(name,row['local'],row['bytes'],row['picks'],
                  [(r['fits'],r['stable'],r['matches'],round(r['spread_m'],2),r['outcome'])
                   for r in row['records']],flush=True)
    if set(report)!={k for k,b in control.items() if b['visits']==2}:
        raise ValueError('Different eligible set')
    with out.open('x') as stream:
        json.dump(ev.plain(report),stream,allow_nan=False,indent=2)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['twins','survey','held','aria','terminal'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--extra',type=Path)
    run(**vars(parser.parse_args()))

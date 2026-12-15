"""Street ablation: fit upright objects, avoiding unconstrained planar sliding.

A separate, explicitly labelled body-frame sensitivity arm estimates a constant
mount tilt from early sidewalk patches only. No reference CSV enters the fit.
"""
import argparse
from hashlib import sha256
import json
import zlib
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from dense_street import graph, e9, ev, ROOT, report
from dense_fit import points, transform
from roman_adapter import T_DEPTH_COLOR


def nominal_mount(frames):
    """Shortest leveling rotation. Only an orientation hypothesis; no lever-arm fit."""
    up = []
    for frame in frames[:15]:
        plane = graph.sidewalk(frame)
        if plane:
            up.append(frame['T_local_camera'][:3,:3].T@plane['up'])
    if len(up)<5:
        raise ValueError('Too few floor patches')
    v = np.median(up,axis=0)
    v /= np.linalg.norm(v)
    normal = T_DEPTH_COLOR[:3,:3].T @ [0.,-1.,0.]
    axis = np.cross(v,normal)
    angle = np.arctan2(np.linalg.norm(axis),v@normal)
    if angle>np.deg2rad(10):
        raise ValueError('Unexpected camera tilt')
    tilt = np.eye(4)
    tilt[:3,:3] = Rotation.from_rotvec(axis*angle/max(np.linalg.norm(axis),1e-10)).as_matrix()
    return tilt


def footprint(stream,obj):
    """Robust circle fit with loose width prior on supported near-vertical samples."""
    parts = []
    for idx,centre in zip(obj['ids'],obj['cloud']):
        f = stream[int(idx)]
        T = f['T_local_camera']
        xyz = transform(points(f,3),T)
        dist = np.linalg.norm(xyz[:,:2]-centre,axis=1)
        dz = xyz[:,2]-T[2,3]
        p = xyz[(dz>.05)&(dz<1.4)&(dist<.5*obj['width']+.12),:2]
        if len(p)>=16:
            parts.append(p[np.linspace(0,len(p)-1,128,dtype=int)])
    c = obj['xy']
    if not parts:
        return c
    p = np.vstack(parts)
    radius = obj['width']/2
    def loss(x):
        return np.r_[np.linalg.norm(p-x[:2],axis=1)-x[2],
                     np.repeat(x[2]-radius,len(p)//8)]
    opt = least_squares(loss,np.r_[c,radius],loss='soft_l1',f_scale=.025,
                        bounds=(np.r_[c-.16,.01],np.r_[c+.16,.5]))
    return opt.x[:2]


def anchors(frames):
    data = graph.summarize(frames)
    return dict(tilt=nominal_mount(frames),centres=[footprint(frames,o) for o in data['objects']]),data


def local_adjust(a,b,k,reference,weights):
    """Regularize a local 2D fit with a fixed global orientation prior."""
    R = np.asarray(reference['R'])
    src = a-a[k]
    y = b-(R@a[k]+reference['t'])
    def loss(x):
        theta = x[2]
        r = np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])@R
        diff = (src@r.T+x[:2]-y)*weights[:,None]
        return np.r_[diff.ravel(),x[2]*5.]
    step = least_squares(loss,np.zeros(3),loss='soft_l1',f_scale=.07).x
    rot = Rotation.from_rotvec([0.,0.,step[2]]).as_matrix()[:2,:2]@R
    return rot, R@a[k]+reference['t']+step[:2]-rot@a[k]

def blind(frames,cap):
    sides = [[f for f in frames if f['robot_id']==r] for r in sorted(set(f['robot_id'] for f in frames))]
    sidecars,summaries = zip(*(anchors(s) for s in sides))
    messages = [graph.packet(d) for d in summaries]
    extra = [graph.packet(d) for d in sidecars]
    first,second = map(graph.decode,messages)
    aux = [json.loads(zlib.decompress(d)) for d in extra]
    proposal = graph.proposal(first['objects'],second['objects'])
    if not proposal['accepted']:
        raise ValueError('No initial proposal')
    best = proposal['best']
    a,b = [np.array([data['centres'][int(pair[j])] for pair in best['pairs']])
           for j,data in enumerate(aux)]
    left,right = [np.asarray(d['tilt']) for d in aux]
    rows = graph.estimates(best,first,second)
    size = sum(map(len,messages+extra))+16+256*len(rows)
    if size>cap:
        raise ValueError('Over budget')
    for k,(i,j) in enumerate(best['pairs']):
        p,q = (graph.leveled(side['anchors'][str(side['objects'][idx]['anchor'])])
               for side,idx in ((first,i),(second,j)))
        distances = np.linalg.norm(a-a[k],axis=1)
        w = np.exp(-.5*(distances/12.)**2)
        R,t = local_adjust(a,b,k,best,w)
        G = np.eye(4)
        G[:2,:2],G[:2,3] = R,t
        rows[k]['upright'] = np.linalg.inv(q)@G@p
        for arm in ('local','upright'):
            rows[k][arm+'_level'] = right@rows[k][arm]@np.linalg.inv(left)
    return dict(rows=rows,bytes=size,cap=cap,tilt=[left,right])


def run(folder,out):
    if out.exists():
        raise FileExistsError(out)
    frozen = json.loads((ROOT/'roman-dense.json').read_bytes())
    if ev.sha(folder/'adapter.json') != frozen['adapter']:
        raise ValueError('Different captures')
    frames = e9.load(folder,features=False)
    result = blind(frames,frozen['budgets']['cold']['bytes'])
    if [r['ids'] for r in result['rows']]!=[r['ids'] for r in frozen['result']['estimates']]:
        raise ValueError('Different anchors')
    result['sha256'] = sha256(json.dumps(ev.plain(result),sort_keys=True,allow_nan=False).encode()).hexdigest()
    result['scores'] = {}
    labels = json.loads((folder/'reference.json').read_bytes())
    for arm in ('local','upright','local_level','upright_level'):
        score = report(result['rows'],labels,arm)
        result['scores'][arm] = score
        print(arm,score.get('rmse'),score.get('passed'))
    with out.open('x') as stream:
        json.dump(ev.plain(result),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))

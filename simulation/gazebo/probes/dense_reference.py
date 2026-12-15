"""E14: do frozen transforms carry the two locally measured sidewalk planes together?

Diagnostic only. Do not select camera pairs, recalibrate poses, or feed a score
to the optimizer. Plane agreement is partly by construction for E13 local.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from mv_roman_graph import sidewalk

BASE = Path(__file__).resolve().parents[1]/'baselines/object-guided-submaps-20261215'


def patch(frame):
    """Reconstruct only the supporting depth rays in the anchor camera."""
    plane = sidewalk(frame)
    if plane is None:
        raise ValueError('Missing E13 sidewalk fit')
    R = frame['T_local_camera'][:3,:3]
    n = R.T @ plane['up']
    h = float(plane['height'])
    z = frame['depth'][::4,::4]
    y,x = np.nonzero((z>.3)&(z<3.))
    rays = np.c_[4*x,4*y,np.ones(len(x))]@np.linalg.inv(frame['K']).T
    xyz = rays*z[y,x,None]
    p = xyz@R.T
    keep = ((p[:,2]<-.15)&(p[:,2]>-.80)&(np.linalg.norm(p[:,:2],axis=1)<2.5)
            &(np.abs(xyz@n+h)<.02))
    return n, h, xyz[keep]


def distances(source,target,T):
    """Depth-to-plane distance and tangent overlap for every source ray."""
    _,_,p = source
    m,k,q = target
    R,t = T[:3,:3],T[:3,3]
    # Do not let a close vertical offset select which samples count. Restrict
    # only in the target tangent plane, not by normal distance.
    moved = p@R.T+t
    project = np.eye(3)-np.outer(m,m)
    gap = cKDTree(q@project).query(moved@project,distance_upper_bound=.1)[0]
    return np.abs(moved@m+k), np.isfinite(gap)


def directed(source,target,T):
    """Signed height at target camera and observations on common ground."""
    n,h,_ = source
    _,k,_ = target
    # n.x + h = 0 maps to (R n).y + h - (R n).t = 0.
    offset = h-(T[:3,:3]@n)@T[:3,3]-k
    d,common = distances(source,target,T)
    return dict(height_difference_m=float(offset),rays=int(common.sum()),
                median_abs_plane_distance_m=float(np.median(d[common]))
                if common.sum()>=100 else None)


def paired(ids,planes,transforms):
    """Compare the same observed source rays across transforms, both ways."""
    rows = []
    for i,(a,b) in enumerate(ids):
        for src,dst,reverse in [(a,b,False),(b,a,True)]:
            ds = {}
            for name,mats in transforms.items():
                T = np.asarray(mats[i])
                ds[name] = distances(planes[src],planes[dst],np.linalg.inv(T) if reverse else T)
            common = np.logical_and.reduce([mask for _,mask in ds.values()])
            medians = ({name:float(np.median(d[common])) for name,(d,_) in ds.items()}
                       if common.sum()>=100 else None)
            rows.append(dict(ids=[src,dst],rays=int(common.sum()),median_m=medians))
    values = [r['median_m'] for r in rows if r['median_m']]
    return dict(contributing_directions=len(values),rows=rows,
                median_m={k:float(np.median([v[k] for v in values]))
                          for k in transforms} if values else None)


def check(a,b,T):
    degrees = np.degrees(np.arccos(np.clip(b[0]@T[:3,:3]@a[0],-1.,1.)))
    return dict(tilt_deg=float(degrees),forward=directed(a,b,T),
                reverse=directed(b,a,np.linalg.inv(T)))


def summary(rows):
    rms = lambda vals: float(np.sqrt(np.mean(np.square(vals))))
    angles = [r['tilt_deg'] for r in rows]
    directions = [r[k] for r in rows for k in ('forward','reverse')]
    shared = [r['median_abs_plane_distance_m'] for r in directions
              if r['median_abs_plane_distance_m'] is not None]
    return dict(pairs=len(rows),tilt_rmse_deg=rms(angles),
                tilt_above_5deg=sum(a>5 for a in angles),
                height_rmse_m=rms([d['height_difference_m'] for d in directions]),
                overlap_directions=len(shared),
                median_overlap_distance_m=float(np.median(shared)) if shared else None)


def run(folder,out,street=None):
    frozen = json.loads((BASE/'roman-dense.json').read_bytes())
    adapter = (folder/'adapter.json').read_bytes()
    if sha256(adapter).hexdigest()!=frozen['adapter']:
        raise ValueError('Different captures')
    metadata = json.loads(adapter)
    pairs = frozen['result']['estimates']
    ids = [row['ids'] for row in pairs]
    transforms = {'coarse':[r['coarse'] for r in pairs],'local':[r['local'] for r in pairs]}
    if street:
        rows = json.loads(street.read_bytes())['rows']
        if [r['ids'] for r in rows]!=ids:
            raise ValueError('Different contacts')
        transforms['dense'] = [r['dense'] for r in rows]
    planes = {}
    for key in sorted({k for pair in ids for k in pair}):
        with np.load(folder/'captures'/(key+'.npz'),allow_pickle=False) as frame:
            planes[key] = patch(frame)
    for name in ('reference','reference_lidar'):
        raw = (folder/(name+'.json')).read_bytes()
        if sha256(raw).hexdigest()!=metadata[name+'_sha256']:
            raise ValueError('Different reference')
        poses = json.loads(raw)
        transforms[name] = [np.linalg.inv(poses[b])@poses[a] for a,b in ids]
    report = dict(adapter=frozen['adapter'],ids=ids,summary={},measurements={})
    report['common_support'] = paired(ids,planes,transforms)
    print('Common rays:',report['common_support']['contributing_directions'],
          report['common_support']['median_m'])
    for arm,matrices in transforms.items():
        checks = [check(planes[a],planes[b],np.asarray(T)) for (a,b),T in zip(ids,matrices,strict=True)]
        report['measurements'][arm] = checks
        report['summary'][arm] = summary(checks)
        print(arm,report['summary'][arm])
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,sort_keys=True,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--street',type=Path)
    run(**vars(parser.parse_args()))

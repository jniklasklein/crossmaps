"""Audit retained, measured native segment IDs in nearly stationary views.

No camera archive is assumed: an entity raster is NOT a segment raster.
Only original positive integer segment samples are paired. Results describe
covered overlapping surfaces, not all pixels, raw eSAM masks, or all frames.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import cv2
import numpy as np


def coordinates(p, k):
    return (p[:, :2] / p[:, 2:]) @ k[:2,:2].T + k[:2,2]


def read_frame(file):
    with np.load(file, allow_pickle=False) as a:
        meta=json.loads(a['metadata'].item())
        depth,rgb,k=a['depth'],a['rgb'],a['K']
        points,ids,colors=[],[],[]
        for n,s in enumerate(meta['surfaces']):
            sid=str(s['local_id'])
            if not sid.isdecimal() or int(sid)<=0:continue
            p=a[f's{n}_points_camera']
            p=p[np.isfinite(p).all(axis=1)&(p[:,2]>.05)]
            uv=np.rint(coordinates(p,k)).astype(int)
            keep=(uv>=0).all(axis=1)&(uv[:,0]<depth.shape[1])&(uv[:,1]<depth.shape[0])
            p,uv=p[keep],uv[keep]
            z=depth[uv[:,1],uv[:,0]]
            keep=np.isfinite(z)&(np.abs(z-p[:,2])<=.025)
            p,uv=p[keep],uv[keep]
            if len(p):
                points.append(p);ids.extend([int(sid)]*len(p));colors.append(rgb[uv[:,1],uv[:,0]])
        def empty_or(groups):return np.vstack(groups) if groups else np.empty((0,3))
        return dict(t=meta['stamp_ns'],r=meta['robot_id'],s=meta['session_id'],seq=meta['seq'],
                    T=a['T_local_camera'],K=k,p=empty_or(points),ids=np.asarray(ids),color=empty_or(colors))


def point_pairs(a,b):
    if (a['r'],a['s']) != (b['r'],b['s']):
        return None
    T=np.linalg.inv(b['T']) @ a['T']
    if (np.linalg.norm(T[:3,3])>.02 or np.arccos(np.clip((np.trace(T[:3,:3])-1)/2,-1,1))>np.deg2rad(1)
            or not 0 < (b['t']-a['t'])/1e9 <= 30 or not np.allclose(a['K'],b['K'])):
        return None
    empty=(np.array([],dtype=int),np.array([],dtype=int))
    if not len(a['p']) or not len(b['p']):return empty
    p=a['p'] @ T[:3,:3].T + T[:3,3]; q=b['p']; ai=np.flatnonzero(p[:,2]>.05); p=p[ai]
    if not len(ai):return empty
    # Find independent correspondences: local names are NOT a matching input.
    hits=cv2.BFMatcher(cv2.NORM_L2,crossCheck=True).match(np.float32(p),np.float32(q))
    if not hits:return empty
    ii=np.asarray([h.queryIdx for h in hits]);bi=np.asarray([h.trainIdx for h in hits])
    p,ai=p[ii],ai[ii]
    d=np.asarray([h.distance for h in hits])
    px=np.linalg.norm(coordinates(p,b['K'])-coordinates(q[bi],b['K']),axis=1)
    good=(d<=.025)&(px<=3)&(np.abs(p[:,2]-q[bi,2])<=.02)
    good&=np.max(np.abs(a['color'][ai].astype(float)-b['color'][bi].astype(float)),axis=1)<=24
    return ai[good],bi[good]


def match(a,b):
    pair=point_pairs(a,b)
    if pair is None:return None
    ai,bi=pair
    different=a['ids'][ai]!=b['ids'][bi]
    return Counter(pairs=1,prior_points=len(a['p']),next_points=len(b['p']),compared=len(ai),
                   changed=int(different.sum()),pairs_with_change=int(np.any(different)))


def audit(directory, cutoff=None):
    directory=Path(directory)
    if cutoff:
        frozen=json.loads(Path(cutoff).read_bytes())
        if directory.name!='benchmark-'+frozen['run_id'] or frozen['associated']!=frozen['retained'] or len(frozen['frames'])!=frozen['retained']:
            raise ValueError('Wrong or incomplete route cutoff')
        files=[directory/'evidence'/f'frame-{fid}.npz' for fid in frozen['frames']]
    else:files=sorted((directory/'evidence').glob('frame-*.npz'))
    by_source=defaultdict(list)
    for file in files:
        f=read_frame(file);by_source[(f['r'],f['s'])].append(f)
    output={}
    for (robot,session),frames in sorted(by_source.items()):
        counter=Counter()
        frames.sort(key=lambda f:f['t'])
        for old,new in zip(frames,frames[1:]):
            counts=match(old,new)
            if counts is not None:counter.update(counts)
        output[f'{robot}/{session}']=dict(captures=len(frames),**counter)
    return dict(recording=directory.name,route_cutoff=bool(cutoff),sources=output)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('recording',type=Path)
    ap.add_argument('--cutoff',type=Path)
    args=ap.parse_args()
    print(json.dumps(audit(args.recording,args.cutoff),indent=2))

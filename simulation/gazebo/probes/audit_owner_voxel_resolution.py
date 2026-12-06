"""Oracle limit of ONE owner per voxel (not achieved mapping accuracy).

Freeze estimated source-local voxels from actual camera depths/poses first;
independently label the sampled depth returns using the run-matched Gazebo
world. A mixed voxel cannot label *all* its returns correctly with a single
instance. Other signals (an image mask, subvoxel parts) can exceed this bound.
No predicted grouping, cross-rover association, or label is written anywhere.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from score_entities import APP
from object_truth import ObjectTruth


def summarize(voxels, labels, names):
    """One source; compare aliased measurements, counting a voxel once per label."""
    if not len(voxels):
        raise ValueError('No known measured returns')
    # Per-(voxel, name) counts; sorting leaves all competing IDs adjacent.
    codes, count = np.unique(voxels * len(names) + labels, return_counts=True)
    keys, label = np.divmod(codes, len(names))
    offsets = np.r_[0, np.flatnonzero(np.diff(keys)) + 1]
    n = np.diff(np.r_[offsets, len(codes)])
    mixed = np.repeat(n > 1, n)
    total = np.bincount(label, weights=count, minlength=len(names)).astype(np.int64)
    ambiguous = np.bincount(label[mixed], weights=count[mixed], minlength=len(names)).astype(np.int64)
    # Even a ground-truth-aware choice of the most frequent owner needs to
    # mislabel some samples (or abstain). A tie does not affect the count.
    irreducible = int(count.sum() - np.maximum.reduceat(count, offsets).sum())
    return dict(samples=len(voxels), occupied_voxels=len(offsets), mixed_voxels=int((n > 1).sum()),
                samples_in_mixed_voxels=int(count[mixed].sum()), unavoidable_mislabeled=int(irreducible),
                per_instance={name:dict(samples=int(total[i]), in_mixed=int(ambiguous[i]))
                              for i,name in enumerate(names) if total[i]})


def boundary_candidates(rows, origin, upper, pitch=.15, threshold=28., min_plane_rms=.012):
    """Flag non-planar or multicolor cells on two captures (not necessarily new views).

    No graph ID or Gazebo label controls allocation. This is a sizing
    experiment; the two captures need not be separated viewpoints.
    """
    shape=np.ceil((upper-origin)/pitch).astype(int)
    seen=[set(),set()];selected=[set(),set()]
    for xyz,rgb in rows:
        if not len(xyz):continue
        key=np.ravel_multi_index(np.floor((xyz-origin)/pitch).astype(int).T,shape)
        keys,index,count=np.unique(key,return_inverse=True,return_counts=True)
        high=np.zeros(len(keys),dtype=bool)
        for c in rgb.astype(float).T:
            mu=np.bincount(index,weights=c)/count
            var=np.bincount(index,weights=c*c)/count - mu*mu
            high |= var >= threshold**2
        # Tangential extent on a single sloped plane is not a depth
        # discontinuity. Use smallest world-space covariance eigenvalue (m²).
        local=xyz-np.floor((xyz-origin)/pitch)*pitch-origin
        mean=np.column_stack([np.bincount(index,weights=c)/count for c in local.T])
        cov=np.zeros((len(keys),3,3))
        for i in range(3):
            for j in range(i+1):
                cov[:,i,j]=cov[:,j,i]=np.bincount(index,weights=local[:,i]*local[:,j])/count-mean[:,i]*mean[:,j]
        nonplanar=(count>=6)&(np.linalg.eigvalsh(cov)[:,0] >= min_plane_rms**2)
        for lane,criterion in enumerate([high & (count>=4), (high & (count>=4)) | nonplanar]):
            votes=set(keys[criterion].tolist())
            selected[lane].update(votes & seen[lane]);seen[lane].update(votes)
    return dict(color=selected[0],rgbd=selected[1])


def experiment(run, sizes=(.15, .075, .05)):
    run = Path(run).resolve()
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',run.name):
        raise ValueError('Specify one timestamped simulation run')
    frozen_raw = (run/'probe-keyframe-truth.json').read_bytes()
    fr = json.loads(frozen_raw)
    if (fr.get('schema') != 1 or fr.get('run_id') != run.name or
            not 0 < len(fr['frames']) == fr['associated'] == fr['retained'] <= 512):
        raise ValueError('No bounded, fully scored route snapshot')
    cfg = json.loads((run/'coordinator-config.json').read_text())
    p = cfg['perception']['parameters']
    extent = float(p.get('grid_size_m',20.))
    origin = np.array([-extent/2, -extent/2, p.get('voxel_z_min_m',-.5)])
    upper = np.array([extent/2,extent/2,p.get('voxel_z_max_m',2.5)])
    near, far, stride = p.get('min_depth_m',.2),p.get('max_depth_m',8.),p.get('stride',8)
    folder = APP/'.runtime'/'collaboration'/('benchmark-'+run.name)/'evidence'
    judge = ObjectTruth.from_sdf(run/'world'/'crossmaps_lab.sdf', physical_surfaces=True)
    names = ['<structure>'] + [judge.instances[i] for i in range(1,len(judge.instances)+1)]
    capture = defaultdict(list)
    for fid,r in fr['frames'].items():
        if not re.fullmatch('[0-9a-f]{20}',fid):
            raise ValueError('Invalid capture ID')
        with np.load(folder/f'frame-{fid}.npz',allow_pickle=False) as npz:
            m = json.loads(str(npz['metadata'].item()))
            if (fid,r['robot'],r['stamp_ns']) != (m['id'],m['robot_id'],m['stamp_ns']):
                raise ValueError('Cross-run or mismatched capture')
            K,T,depth,rgb = npz['K'],npz['T_local_camera'],npz['depth'],npz['rgb']
        z=depth[::stride,::stride]
        v,u=np.indices(z.shape,dtype=np.float64)
        x=(u*stride-K[0,2])/K[0,0]
        y=(v*stride-K[1,2])/K[1,1]
        xyz=(np.stack([x*z,y*z,z],axis=-1) @ T[:3,:3].T) + T[:3,3]
        valid=(z>near)&(z<far)&((xyz>=origin)&(xyz<upper)).all(axis=2)
        # Known labels depend on GT, but neither grid pose nor resolution does.
        truth=judge.label(depth,K,np.asarray(r['T_world_camera']),stride=stride)
        capture[m['robot_id'],m['session_id']].append((xyz[valid],truth[valid],rgb[::stride,::stride][valid]))
    result={}
    for (robot,_session), rows in capture.items():
        if robot in result:raise ValueError('Expected one session per rover')
        selected=boundary_candidates(((r[0],r[2]) for r in rows),origin,upper)
        xyz=np.concatenate([r[0] for r in rows]);labels=np.concatenate([r[1] for r in rows])
        known=labels>=0;xyz,labels=xyz[known],labels[known]
        arms={}; grids={}
        for size in sizes:
            shape=np.ceil((upper-origin)/size).astype(int)
            ijk=np.floor((xyz-origin)/size).astype(int)
            voxels=np.ravel_multi_index(ijk.T,shape)
            arms[str(size)]=summarize(voxels,labels,names)
            grids[size]=voxels
        if .15 in grids and .05 in grids:
            # Disjoint addresses for coarse and subdivided cells. Choose levels
            # from color alone, then compute an oracle one-owner error bound.
            for lane,candidates in selected.items():
                split=np.isin(grids[.15],list(candidates))
                addresses=np.where(split,grids[.05],-1-grids[.15])
                name='adaptive_'+lane
                arms[name]=summarize(addresses,labels,names)
                arms[name]['split_coarse_cells']=int(np.unique(grids[.15][split]).size)
        result[robot] = arms
    return dict(run=run.name,cohort_sha256=hashlib.sha256(frozen_raw).hexdigest(),
                frames=len(fr['frames']),stride=stride,control_voxel_m=p.get('voxel_size_m',.15),
                policy='Known registered measured depth, one oracle owner per estimated local cell, no joins across sources, void excluded.',
                rovers=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path)
    args=p.parse_args()
    if args.output and ('.runtime' in args.output.resolve().parts or args.output.exists()):
        p.error('Provide a new output outside recordings')
    result=experiment(args.run)
    if args.output:
        with args.output.open('x') as f:
            json.dump(result,f,indent=2,allow_nan=False);f.write('\n')
    else:print(json.dumps(result,indent=2,allow_nan=False))

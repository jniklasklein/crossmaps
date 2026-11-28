#!/usr/bin/env python3
"""Offline shadow veto on retained RGB-D loop measurements. Never alters a map.

Run using the ROS/model Python on explicit completed twin-room recordings.
Truth labels are evaluation-only. The veto sees only two images, depths,
intrinsics, and the recorded source-optical → target-optical measurement.
"""
import argparse
from collections import Counter
from functools import lru_cache
import json
from pathlib import Path
import re
import zipfile

import numpy as np

if __package__:
    from .score_separation import load_json, member, plain_file
else:
    from score_separation import load_json, member, plain_file


POLICY = dict(grid=[8, 6], minimum_visible_tiles=12, minimum_tile_samples=12,
              log_chroma_threshold=.32, minimum_bad_tiles=6, minimum_bad_fraction=.18,
              minimum_bad_columns=4, minimum_bad_rows=2, directional_cosine=.8,
              depth_agreement_absolute_m=.08, depth_agreement_relative=.025)


def direction(a, b, T):
    """Evaluate on a fixed sparse grid in source coordinates; omit occluded rays."""
    cols, rows = POLICY['grid']
    h, w = a['depth'].shape
    H, W = b['depth'].shape
    # Equal support per image region at different acquisition resolutions.
    y, x = np.meshgrid(np.arange(h//144, h, max(1,h//72)),
                       np.arange(w//192, w, max(1,w//96)), indexing='ij')
    x, y = x.ravel(), y.ravel()
    z = a['depth'][y,x]
    ok = np.isfinite(z) & (z > .12) & (z <= 12.)
    x, y, z = x[ok], y[ok], z[ok]
    k, l = a['K'], b['K']
    p = np.column_stack(((x-k[0,2])*z/k[0,0], (y-k[1,2])*z/k[1,1], z))
    p = p @ T[:3,:3].T + T[:3,3]
    ok = p[:,2] > .12
    p, x, y = p[ok], x[ok], y[ok]
    u = np.rint(l[0,0]*p[:,0]/p[:,2] + l[0,2]).astype(int)
    v = np.rint(l[1,1]*p[:,1]/p[:,2] + l[1,2]).astype(int)
    ok = (u>=0) & (u<W) & (v>=0) & (v<H)
    x,y,u,v,p = x[ok],y[ok],u[ok],v[ok],p[ok]
    observed = b['depth'][v,u]
    # Both nearer occluders and missing/inconsistent surfaces are unknown
    # for colour testing; a mismatch in depth alone never becomes a veto.
    ok = (np.isfinite(observed) & (observed>.12) & (observed<=12.)
          & (np.abs(observed-p[:,2]) <= POLICY['depth_agreement_absolute_m']
             + POLICY['depth_agreement_relative']*p[:,2]))
    x,y,u,v = x[ok],y[ok],u[ok],v[ok]
    a_rgb = a['rgb'][y,x]; b_rgb = b['rgb'][v,u]  # persisted OpenCV BGR
    ok = ((a_rgb.max(axis=1)>24) & (a_rgb.max(axis=1)<251)
          & (b_rgb.max(axis=1)>24) & (b_rgb.max(axis=1)<251))
    def chroma(rgb):
        color = np.log(np.maximum(rgb[ok].astype(np.float32),4.))
        return color[:,[2,0]] - color[:,1:2]
    delta = chroma(a_rgb)-chroma(b_rgb)
    cell = (y[ok]*rows//h)*cols + x[ok]*cols//w
    support, ids, changes = 0, [], []
    for i in range(rows*cols):
        d = delta[cell==i]
        if len(d) < POLICY['minimum_tile_samples']:
            continue
        support += 1
        med = np.median(d, axis=0)
        if np.linalg.norm(med)>POLICY['log_chroma_threshold']:
            ids.append(i); changes.append(med)
    mask = np.asarray(ids, dtype=int)
    if changes:
        vec = np.array(changes)
        unit = vec / np.linalg.norm(vec,axis=1,keepdims=True)
        # A common hue shift must span the view; unrelated local outliers
        # cannot vote for one another. Use a deterministic largest consensus.
        agrees = unit @ unit.T >= POLICY['directional_cosine']
        mask = mask[agrees[np.argmax(agrees.sum(axis=1))]]
    n = len(mask)
    enough = support>=POLICY['minimum_visible_tiles']
    veto = (enough and n>=POLICY['minimum_bad_tiles'] and n>=POLICY['minimum_bad_fraction']*support
            and len(np.unique(mask%cols))>=POLICY['minimum_bad_columns']
            and len(np.unique(mask//cols))>=POLICY['minimum_bad_rows'])
    return dict(supported=support, coherent=n, rays=len(delta), veto=bool(veto), sufficient=enough)


def assess(a, b, T):
    T = np.asarray(T,dtype=float)
    if (T.shape!=(4,4) or not np.isfinite(T).all() or not np.allclose(T[3], [0,0,0,1])
            or not np.allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-4)
            or abs(np.linalg.det(T[:3,:3])-1.)>1e-4):
        raise ValueError("Invalid optical measurement")
    f, r = direction(a,b,T), direction(b,a,np.linalg.inv(T))
    verdict = ('insufficient' if not f['sufficient'] or not r['sufficient'] else
               'contradiction' if f['veto'] and r['veto'] else 'no_veto')
    return dict(verdict=verdict, forward=f, reverse=r)


def stress(frame, kind):
    if kind=='original':
        return frame
    altered = dict(frame)
    color = frame['rgb'].copy()
    if kind=='exposure':
        color = np.rint(color.astype(float)*.70).astype(np.uint8)
    elif kind=='color_cast':
        # Deliberately strong cross-camera white-balance error. A global
        # sensor/illuminant shift can masquerade as a real pigment mismatch.
        color[:,:,2]=np.rint(color[:,:,2].astype(float)*.5).astype(np.uint8)
    else:
        h,w = color.shape[:2]
        region=np.s_[h//8:7*h//8, 3*w//8:5*w//8]  # 18.75% of the image
        color[region] = [60,30,200]
        if kind=='foreground':
            altered['depth']=frame['depth'].copy()
            altered['depth'][region]=.5
        elif kind!='recolor_patch':
            raise ValueError('Unknown stress')
    altered['rgb']=color
    return altered


def read_rasters(folder, key):
    path = folder/f'frame-{key}.npz'
    plain_file(path,32*1024**2)
    with zipfile.ZipFile(path) as z:
        if any(z.getinfo(n+'.npy').file_size>12*1024**2 for n in ('rgb','depth','K')):
            raise ValueError("Exceeded raster size cap")
        arrays = {}
        for name,dt,ndim in [('rgb','uint8',3),('depth','float32',2),('K','float64',2)]:
            with z.open(name+'.npy') as stream:
                if np.lib.format.read_magic(stream) != (1,0):
                    raise ValueError("Unexpected raster encoding")
                shape,_,dtype=np.lib.format.read_array_header_1_0(stream)
                if (len(shape)!=ndim or dtype!=np.dtype(dt) or
                        any(type(s) is not int or not 1<=s<=4096 for s in shape) or
                        np.prod(shape,dtype=int)*dtype.itemsize+stream.tell()!=z.getinfo(name+'.npy').file_size):
                    raise ValueError("Invalid stored raster")
            with z.open(name+'.npy') as stream:
                arrays[name]=np.load(stream,allow_pickle=False)
    rgb,dep,k = (arrays[n] for n in ('rgb','depth','K'))
    if (rgb.shape != (*dep.shape,3) or k.shape!=(3,3) or not np.isfinite(k).all()
            or min(k[0,0],k[1,1])<=0):
        raise ValueError("Invalid RGB-D/calibration dimensions")
    return arrays


def run_audit(run, stresses=('original',)):
    folder = Path(run)/'evidence'
    report=load_json(folder/'evaluation.json',1024**2)
    bench=report['benchmark']
    if (report.get('status')!='ready' or bench.get('status')!='completed'
            or report.get('run_id')!=bench['run_id'] or bench.get('scenario_id')!='twin_rooms_v1'
            or bench.get('protocol_clean') is not True or bench.get('complete_telemetry') is not True):
        raise ValueError('Requires a clean completed twin-room run with ground-truth scoring')
    state=load_json(folder/'state.json',32*1024**2)
    if state.get('schema')!='crossmaps_collaborative_store_v1':
        raise ValueError('Unsupported store')
    windows=[w for w in bench['windows'] if w['kind'] in ('alias_negative','rendezvous') and w['status']=='closed']
    lookup={}; missing=0
    if set(state['robots'])!={'rover_a','rover_b'} or set(state['robots'].values())!=set(state['sessions']):
        raise ValueError('Unexpected source sessions')
    for robot,src in state['robots'].items():
        sess=state['sessions'][src]; keys=sess['keyframe_ids']
        if len(keys)>2048: raise ValueError('Oversized keyframe index')
        for key in keys:
            if not re.fullmatch('[0-9a-f]{20}',key) or key in lookup: raise ValueError('Invalid frame index')
            path=folder/f'frame-{key}.npz'
            try:
                plain_file(path,32*1024**2)
                with zipfile.ZipFile(path) as z:
                    meta=member(z,'metadata',metadata=True)
                if (meta['id']!=key or meta['robot_id']!=robot or meta['source_id']!=src
                        or meta['session_id']!=sess['session_id'] or type(meta['stamp_ns'])!=int):
                    raise ValueError('Mismatched frame identity')
                w=next((w for w in windows if w['start_ns']<=meta['stamp_ns']<=w['end_ns']),None)
                lookup[key]=(robot,w)
            except (OSError,KeyError,ValueError,TypeError,zipfile.BadZipFile):
                missing+=1
    def blank():
        return Counter({k:0 for k in ('contradiction','no_veto','insufficient','unreadable')})
    results={kind:{w['id']:blank() for w in windows} for kind in stresses}
    active={kind:blank() for kind in stresses}
    counted=Counter()
    @lru_cache(maxsize=8)
    def raster(key):
        return read_rasters(folder,key)
    edges=state['constraints'].values()
    if len(edges)>8192: raise ValueError("Oversized constraint index")
    for e in edges:
        if e.get('kind')!='loop' or 'T_targetcamera_sourcecamera' not in e: continue
        a,b=e.get('source_frame'),e.get('target_frame')
        if a not in lookup or b not in lookup:
            counted['missing_frame']+=1
            if e.get('active') and e.get('state')=='accepted':
                for dst in active.values(): dst['unreadable']+=1
            continue
        ra,wa=lookup[a]; rb,wb=lookup[b]
        accepted = bool(e.get('active') and e.get('state')=='accepted' and ra!=rb)
        same = bool(ra!=rb and wa and wb and wa['id']==wb['id'])
        if not same: counted['outside_same_hold']+=1
        if not same and not accepted: continue
        for kind in stresses:
            try:
                verdict=assess(raster(a),stress(raster(b),kind),e['T_targetcamera_sourcecamera'])['verdict']
            except (KeyError,ValueError,TypeError,OSError,zipfile.BadZipFile):
                verdict='unreadable'
            if accepted: active[kind][verdict]+=1
            if same:
                dst=results[kind][wa['id']]
                dst[verdict]+=1
                if accepted: dst['active_'+verdict]+=1
    raster.cache_clear()
    return dict(run_id=bench['run_id'],appearance=bench['appearance'],retrieval=bench['experiment']['retrieval_mode'],
        profile=bench['experiment']['sensor_profile'],seed=bench['experiment']['noise_seed'],
        frozen_loop_totals={k:report['loops'].get(k) for k in ('evaluated','correct','accepted_evaluated','accepted_correct')},
        missing_frame_metadata=missing,excluded_edges=counted,
        windows=[dict(id=w['id'],kind=w['kind'],full_run_verified=w['counts']['verified'],
                      gt_correct=w['counts']['correct_verified'],gt_wrong=w['counts']['wrong_verified'],
                      gt_unscored=w['counts']['unscored_verified']) for w in windows],
        stress_results=results,whole_retained_active_cross_rover=active,
        note='Stored loop edges, not all candidates or a graph replay. Stop-time store can include checks '
             'after the frozen trial report. Same-gallery capture labels are visibility opportunities; '
             'frozen GT verdict counts given separately. A no-veto does not establish a correct match.')


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recordings',nargs='+',type=Path)
    p.add_argument('--stress',action='store_true',help='Synthetic exposure, local foreground/recolor and global colour-cast trials')
    args=p.parse_args()
    if len(args.recordings)>16: p.error('Pass at most 16 explicit recordings')
    modes=('original','exposure','foreground','recolor_patch','color_cast') if args.stress else ('original',)
    try:
        data=[run_audit(path,modes) for path in args.recordings]
    except (OSError,KeyError,TypeError,ValueError) as exc:
        p.exit(1,f'Unavailable: {exc}\n')
    print(json.dumps(dict(policy=POLICY,runs=data),indent=2,allow_nan=False))


if __name__=='__main__':
    main()

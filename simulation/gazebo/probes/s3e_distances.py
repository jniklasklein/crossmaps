"""Audit the distances behind the 8 m verification failures, without new decisions.

Keep the original matcher and training pixels fixed. Evaluate the more distant
of the two depth patches so a near object in one image cannot mask a distant
one in the other. A depth hypothesis is not evidence the match is correct.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

import s3e_replay as e9
from collab_pnp import reprojection_partition
from collab_visual_matches import visual_matches


def estimates(frame, uv):
    """Median of valid pixels, requiring five neighbors; no upper bound."""
    z = frame['depth']
    h, w = z.shape
    x, y = np.rint(uv).astype(int).T
    valid = (x>0) & (y>0) & (x<w-1) & (y<h-1)
    window = np.lib.stride_tricks.sliding_window_view(z, (3,3))
    patch = window[y[valid]-1, x[valid]-1].reshape(-1,9)
    present = np.isfinite(patch) & (patch>.15)
    enough = present.sum(axis=1)>=5
    depth = np.full(len(uv), np.nan)
    depth[np.flatnonzero(valid)[enough]] = np.nanmedian(
        np.where(present[enough], patch[enough], np.nan), axis=1)
    return depth


def audit(folder, control):
    if not control['control'] or control['max_verification_depth_m'] != 8:
        raise ValueError('Expected the original 8 m control')
    frames = e9.load(folder,features=False)
    by_id = {f['id']:f for f in frames}
    rows = control['all_observations']['depth_audit']['sample']

    def measure(row):
        a,b = sorted((by_id[k] for k in row['pair']),key=e9.ev.geometry._capture_key)
        if any(f['input_sha256'] != control['inputs'][f['id']]['input_sha256'] for f in (a,b)):
            raise ValueError('Changed input')
        fit = e9.ev.geometry.verify_rgbd(a,b,**e9.ev.VERIFY)
        matcher = e9.ev.geometry._orb_matches if fit['matcher'].startswith('orb_') else visual_matches
        x,y,_ = matcher(a,b)
        train,_ = reprojection_partition(a,b,x,y)
        masks = [int((p&q).sum()) for p,q in zip(e9._depth_masks(a,x[train]),e9._depth_masks(b,y[train]))]
        if [len(train),*masks] != [row[k] for k in ('train','present','in_range','stable')]:
            raise ValueError('Different control audit')
        return np.maximum(estimates(a,x[train]),estimates(b,y[train]))

    with e9.ev.worker_settings(len(frames)), ThreadPoolExecutor(5) as pool:
        z = np.concatenate(list(pool.map(measure,rows)))
    finite = z[np.isfinite(z)]
    edges = [0,8,12,16,24,40,80,160]
    return dict(pairs=len(rows), training=len(z), missing=len(z)-len(finite),
                lower_bounds_m=edges, counts=np.histogram(finite,[*edges,np.inf])[0].tolist(),
                median_max_patch_m=float(np.median(finite)) if len(finite) else None)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('control',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    report = audit(args.folder,json.loads(args.control.read_bytes()))
    with args.out.open('x') as out:
        json.dump(report,out,allow_nan=False,indent=2)
        out.write('\n')

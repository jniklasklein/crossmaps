"""Do retained DINO descriptors distinguish two parts from two nearby objects?

Read-only diagnosis, not a training set. Compare different source segment IDs
seen in the same optical frame with measured points within 25 cm. Neither
estimated robot poses nor global alignment enter this comparison.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path
import sys
from threading import Lock
from types import SimpleNamespace

import numpy as np

from score_entities import APP, load_cohort


def cosine(a, b):
    if a.size == 0 or a.shape != b.shape:
        return None
    denom = np.linalg.norm(a)*np.linalg.norm(b)
    return float(np.clip(a @ b / denom, -1, 1)) if denom > 1e-6 else None


def separation(pos, neg):
    if not pos or not neg:
        return None
    p, n = np.asarray(pos)[:, None], np.asarray(neg)
    return float(np.mean((p > n) + .5*(p == n)))


def load_dense_dino():
    """Local weights only; same full-frame preprocessing/forward as ROS, but no ROS node."""
    import torch
    sys.path.insert(0,str(APP))
    from crossmaps_v2_node import CrossMapsNode
    torch.set_num_threads(2)
    hub=Path(torch.hub.get_dir())
    repo=hub/'facebookresearch_dinov2_main'
    ckpt=hub/'checkpoints/dinov2_vits14_pretrain.pth'
    if not (repo/'hubconf.py').is_file() or not ckpt.is_file():
        raise FileNotFoundError('Cached DINOv2 ViT-S/14 repo and checkpoint required; no downloads')
    model=torch.hub.load(str(repo),'dinov2_vits14',source='local',pretrained=False)
    model.load_state_dict(torch.load(ckpt,map_location='cpu',weights_only=True),strict=True)
    class Dense:
        device='cpu'
        dinov2_model=model.eval().requires_grad_(False)
        dinov2_patch_size=14
        inference_lock=Lock()
        _dinov2_preprocess_rgb=CrossMapsNode._dinov2_preprocess_rgb
        encode=CrossMapsNode.compute_dinov2_dense_features
        def get_parameter(self,key):
            return SimpleNamespace(value={'dinov2_input_size':518,'use_dinov2_features':True}[key])
    return Dense()


def patch_descriptors(dense, points, K):
    """Mean of distinct foreground-supported unit tokens and a single representative patch.

    The latter mimics a reproducible click: the most-supported token with a
    row-major tie break. Never select a patch using an oracle silhouette.
    """
    p=np.asarray(points)
    p=p[np.isfinite(p).all(axis=1)&(p[:,2]>0)]
    meta=dense['meta']; features=dense['features']
    uv=(p@K.T)[:,:2]/p[:,2:]
    uv=uv[((uv>=0)&(uv<[meta['orig_w'],meta['orig_h']])).all(axis=1)]
    if not len(uv): return None
    xy=np.floor((uv*[meta['scale_x'],meta['scale_y']]+[meta['offset_x'],meta['offset_y']])/meta['patch_size']).astype(int)
    cells,n=np.unique(xy[:,1]*features.shape[1]+xy[:,0],return_counts=True)
    tokens=features.reshape(-1,features.shape[-1])[cells]
    return tokens.mean(axis=0),tokens[n.argmax()],set(cells.tolist())


def score(sim, dense_model=None):
    cohort = load_cohort(sim)
    store = APP/'.runtime'/'collaboration'/('benchmark-'+sim.name)/'evidence'
    by_frame = defaultdict(dict)
    for r in cohort['rows']:
        if r['kind'] == 'object':
            by_frame[r['frame']][r['raw_sid']] = r
    track_pairs = defaultdict(list)
    dense_frames=overlapping_support=pair_observations=0
    for fid, eligible in by_frame.items():
        if len(eligible) < 2:
            continue
        with np.load(store/f'frame-{fid}.npz', allow_pickle=False) as f:
            meta = json.loads(str(f['metadata']))
            obs = []
            dense=None
            pooled={}
            for i,s in enumerate(meta['surfaces']):
                r = eligible.get(str(s['local_id']))
                if r and s['quality'] >= .3:
                    obs.append((r, f[f's{i}_points_camera'], f[f's{i}_dino'], f[f's{i}_clip']))
            for (a,p,d,c),(b,q,e,h) in combinations(obs, 2):
                dino, clip = cosine(d,e), cosine(c,h)
                if dino is None or clip is None:
                    continue  # common population for all cue comparisons
                delta = p[:,None,:]-q[None,:,:]
                dsq = np.einsum('ijk,ijk->ij',delta,delta)
                gap = float(np.sqrt(dsq.min()))
                if gap > .25:
                    continue
                key = tuple(sorted((a['segment'], b['segment'])))
                # Distance/contact without appearance, same cohort as DINO/CLIP.
                cues=(dino,clip,-gap)
                if dense_model is not None:
                    if dense is None:
                        # The archive uses OpenCV BGR despite the historical 'rgb' field.
                        dense=dense_model.encode(np.ascontiguousarray(f['rgb'][:,:,::-1]))
                        dense_frames+=1
                    for row,xyz in ((a,p),(b,q)):
                        if row['segment'] not in pooled:
                            pooled[row['segment']]=patch_descriptors(dense,xyz,f['K'])
                    da,db=pooled[a['segment']],pooled[b['segment']]
                    if da is None or db is None: continue
                    extra=(cosine(da[0],db[0]),cosine(da[1],db[1]))
                    if None in extra: continue
                    cues+=extra
                    overlapping_support+=int(bool(da[2]&db[2]))
                pair_observations+=1
                track_pairs[key].append((a['truth']==b['truth'], *cues))
    groups = [[],[]]
    ambiguous = 0
    for items in track_pairs.values():
        if len({v[0] for v in items}) != 1:
            ambiguous += 1
            continue
        groups[int(items[0][0])].append(np.median([v[1:] for v in items], axis=0))
    result = {}
    names=('DINO','CLIP','nearest_distance')+(('dense_DINO_pool','dense_DINO_patch') if dense_model else ())
    for i,cue in enumerate(names):
        neg,pos = [[float(row[i]) for row in group] for group in groups]
        result[cue] = dict(auc=separation(pos,neg), same_median=float(np.median(pos)) if pos else None,
                           neighbor_median=float(np.median(neg)) if neg else None)
    return dict(run=sim.name,same_object_pairs=len(groups[1]),neighbor_pairs=len(groups[0]),
                changing_truth_excluded=ambiguous,cues=result,pair_observations=pair_observations,
                dense_frames=dense_frames, overlapping_token_observations=overlapping_support if dense_model else None)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--dense-dino',action='store_true',help='Also measure current-frame DINO patch tokens; 2-thread CPU and cached local weights only')
    args=ap.parse_args()
    encoder=load_dense_dino() if args.dense_dino else None
    for run in args.runs:
        print(json.dumps(score(run,encoder), allow_nan=False), flush=True)

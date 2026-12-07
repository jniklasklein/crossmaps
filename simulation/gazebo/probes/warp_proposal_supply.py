"""Post-prediction oracle diagnostic for the atrium clip. Not an identity score.

Does a separate, clean mask for each neighboring pot exist *before* association?
Test the actual native proposal bank and, optionally, the existing independent
multi-scale RGB-D generator. Never pass Gazebo IDs or masks into either generator.
"""
import argparse
from collections import Counter, defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np


def distinct_pair(a, b):
    """Two qualifying masks with DIFFERENT source indices, one for each object."""
    return bool(a and b and len(set(a).union(b)) >= 2)


def judge(masks, gt, names, min_pixels=12):
    masks = np.asarray(masks)
    if masks.dtype != bool or masks.ndim != 3 or masks.shape[1:] != gt.shape:
        raise ValueError('Mask grid must be N x H x W, boolean, at the GT sampling sites')
    labeled = gt >= 0  # 0 is modeled background; negative labels are unknown
    counts = np.bincount(gt[labeled], minlength=max(names) + 1)
    ids = [i for i in sorted(names) if counts[i] >= min_pixels]
    pot_ids = [i for i in ids if names[i].startswith('tile_atrium/terracotta_')]
    areas = np.count_nonzero(masks & labeled, axis=(1, 2))
    intersection = {i: masks[:, gt == i].sum(axis=1) for i in ids}
    eligible, objects = {}, {}
    for i in ids:
        hits = intersection[i]
        iou = hits / np.maximum(1, areas + counts[i] - hits)
        okay = iou >= .5
        if i in pot_ids:
            for other in pot_ids:
                # Disallow claims covering >=10% of another pot with >=6 measured grid pixels.
                if other != i:
                    okay &= intersection[other] < max(6, np.ceil(.1 * counts[other]))
        eligible[i] = np.flatnonzero(okay).tolist()
        objects[names[i]] = dict(visible=1, has_iou50=int(np.any(iou >= .5)),
                                 has_clean_iou50=int(bool(eligible[i])),
                                 best_iou=float(iou.max(initial=0)))
    pairs = [distinct_pair(eligible[a], eligible[b]) for a,b in combinations(pot_ids, 2)]
    return objects, dict(visible_pairs=len(pairs), with_two_clean_distinct_masks=sum(pairs))


def run(clip, proposals, broad):
    manifest = json.loads((clip/'manifest.json').read_bytes())
    names = {int(k):v for k,v in manifest['evaluation']['instances'].items()}
    if manifest['evaluation']['stride'] != 4:
        raise ValueError('Expected stride-4 evaluation raster')
    objects = defaultdict(lambda: defaultdict(Counter))
    pairs = defaultdict(Counter)
    counts = Counter()
    for robot, frames in sorted(manifest['robots'].items()):
        for row in frames:
            banks = {}
            if proposals:
                with np.load(proposals/robot/(str(row['stamp_ns'])+'.npz'), allow_pickle=False) as p:
                    if int(p['stamp_ns']) != row['stamp_ns']: raise ValueError('Mismatched mask capture')
                    native = np.unpackbits(p['bits'], axis=-1, count=int(p['width'])).astype(bool)
                    n_esam = int(p['n_esam'])
                    if not 0 <= n_esam <= len(native): raise ValueError('Invalid native proposal split')
                    banks.update(esam=native[:n_esam], native_including_rgbd=native)
            if broad:
                from replay_dense_observations import predict
                with np.load(clip/row['path'], allow_pickle=False) as f:
                    if int(f['stamp_ns']) != row['stamp_ns']: raise ValueError('Mismatched depth capture')
                    banks['broader_rgbd_only'] = predict(f['bgr'], f['depth'])[0]
            with np.load(clip/'evaluation'/row['path'], allow_pickle=False) as g:
                gt = g['labels']
            for arm, masks in banks.items():
                obj, pair = judge(masks, gt, names)
                counts[arm] += 1
                pairs[arm].update(pair)
                for name, stats in obj.items():
                    objects[arm][name].update(stats)
    for grouped in objects.values():
        for stats in grouped.values():
            stats['mean_best_iou'] = stats.pop('best_iou')/stats['visible']
    return dict(captures=counts, per_object=objects, neighbor_pairs=pairs,
                scope='Best attainable silhouette at IoU >=0.5; oracle selection AFTER prediction is not instance discovery, local ID, or shared ID.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip', type=Path)
    p.add_argument('--proposals', type=Path, help='Actual packed native masks from the preassignment replay')
    p.add_argument('--broad-rgbd', action='store_true', help='Also judge the existing larger offline RGB-D proposal bank')
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if not (a.proposals or a.broad_rgbd): p.error('Choose at least one proposal bank')
    result = run(a.clip, a.proposals, a.broad_rgbd)
    with a.output.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')

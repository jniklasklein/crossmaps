"""Evaluator only: diagnose what local aliasing could fix on finished predictions.

Counts are object-exposures, not unique instances or achievable ID accuracy.
Uncertainty is not a measured owner. Unknown GT is ignored; pixels on known
generic structure (label zero) still count against ownership purity.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np


def view_support(owners, truth):
    a, g = np.asarray(owners), np.asarray(truth)
    if a.shape != g.shape or g.ndim != 2 or a.dtype.kind not in 'iu' or g.dtype.kind not in 'iu':
        raise ValueError('Need matching integer grids')
    keep = g >= 0
    if not np.any(keep):
        return []
    # Keep palette values per view; we only count groupability within an exposure.
    # Signed tentative and zero owners are both unclaimed. Never alias them.
    labels, iy = np.unique(g[keep], return_inverse=True)
    ids, ix = np.unique(np.maximum(a[keep], 0), return_inverse=True)
    hist = np.bincount(iy.ravel()*len(ids)+ix.ravel(),
                       minlength=len(ids)*len(labels)).reshape(len(labels), len(ids))
    owned = hist[:, ids > 0]
    sizes = owned.sum(axis=0)
    result = []
    for row, label in enumerate(labels):
        count = int(hist[row].sum())
        if label == 0 or count < 12:
            continue
        h = owned[row]
        # Match the existing camera judge for eligible views/ownership/purity.
        n = int(h.sum())
        need = max(6, .2*count, .6*n)
        clean = h * 5 >= sizes * 4
        peak = int(h.argmax()) if n else None
        if n < max(6, .2*count):
            reason = 'insufficient_claimed_pixels'
        elif h[peak] >= need and clean[peak]:
            reason = 'already_clean_dominant'
        elif h[clean].sum() >= need:
            # Only an optimistic *diagnostic*: per-frame GT picks all clean
            # contributors, without checking temporal/geometric compatibility.
            reason = 'enough_pixels_in_separate_clean_parts'
        else:
            reason = 'would_need_impure_parts_or_new_measurements'
        result.append((int(label), reason))
    return result


def audit(clip, baseline):
    data = (clip/'manifest.json').read_bytes()
    m = json.loads(data)
    names = {int(k):v for k,v in m['evaluation']['instances'].items()}
    all_views, focus, classes = Counter(), Counter(), {'furnishings':Counter(), 'architecture':Counter()}
    nframes = 0
    for robot, rows in sorted(m['robots'].items()):
        for row in rows:
            stamp = int(row['stamp_ns'])
            with (np.load(baseline/'rasters'/robot/f'{stamp}.npz', allow_pickle=False) as pred,
                  np.load(clip/'evaluation'/row['path'], allow_pickle=False) as gt):
                if int(pred['stamp_ns']) != stamp:
                    raise ValueError('Prediction stamp mismatch')
                counts = view_support(pred['owners'], gt['labels'])
            for idx, reason in counts:
                name = names[idx]
                all_views[reason] += 1
                classes['architecture' if name.startswith('architecture/') else 'furnishings'][reason] += 1
                if name.startswith('tile_atrium/terracotta_'):
                    focus[reason] += 1
            nframes += 1
    return dict(schema=1, manifest_sha256=hashlib.sha256(data).hexdigest(),
                exposures=nframes, object_views=sum(all_views.values()), all_views=all_views,
                by_kind=classes, terracotta_pot_views=focus,
                interpretation='Per-view GT-only diagnosis of frozen native owners, not a mapper or measured improvement. Clean part = >=80% of claimed known sites on this physical object. Opportunity requires >=12 visible sites; a dominant owner must cover >=6 sites, >=20% of target, and >=60% of claimed target sites.')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('clip', type=Path)
    p.add_argument('baseline', type=Path)
    p.add_argument('--out', type=Path)
    args = p.parse_args()
    output = json.dumps(audit(args.clip, args.baseline), indent=2, sort_keys=True)
    if args.out:
        if args.out.exists():
            p.error('Refusing to overwrite an existing report')
        args.out.write_text(output+'\n')
    else:
        print(output)

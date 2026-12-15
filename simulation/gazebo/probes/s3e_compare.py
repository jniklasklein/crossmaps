"""Paired range diagnostics. No reference data, registrations or decisions are changed."""
import argparse
import json
from pathlib import Path

import numpy as np

from s3e_score import stats
from s3e_range import CAPS, report_name


def bands(folder):
    """Report dense input coverage *before* patch and feature checks."""
    raw = []
    for path in sorted((folder/'captures').glob('*.npz')):
        with np.load(path,allow_pickle=False) as data:
            z = data['depth']
            valid = np.isfinite(z) & (z>.15)
            raw.append([np.mean(valid if cap is None else valid & (z<cap)) for cap in CAPS])
    return [stats(col) for col in zip(*raw)]


def consistent(row, first):
    """Return local and cross-rover paired changes relative to the 8m result."""
    control = {}
    for key in ('local_pairs','all_observations'):
        old, new = (v[key] if key=='local_pairs' else v[key]['pairs'] for v in (first,row))
        if [r['pair'] for r in new] != [r['pair'] for r in old]:
            raise ValueError('Unpaired observations')
        groups = {'all':list(range(len(new)))}
        if key == 'local_pairs':
            groups['burst'] = [i for i,r in enumerate(old) if r['dt_s']<1]
        control[key] = {}
        for label,idx in groups.items():
            kept = [i for i in idx if new[i]['ok']]
            gained = [i for i in kept if not old[i]['ok']]
            lost = [i for i in idx if old[i]['ok'] and not new[i]['ok']]
            totals = dict(checks=len(idx), verified=len(kept), gained=len(gained), lost=len(lost))
            if key == 'local_pairs':
                for metric in ('rmse_m','delta_m','delta_deg'):
                    totals[metric] = stats(new[i][metric] for i in kept)
                    totals['new_'+metric] = stats(new[i][metric] for i in gained)
            control[key][label] = totals
    return control

def compare(folder, directory):
    out = {}
    for cap,src in zip(CAPS,bands(folder)):
        r = json.loads((directory/report_name(cap)).read_bytes())
        if cap == 8:
            base = r
        if r['max_verification_depth_m'] != cap or r['inputs'] != base['inputs']:
            raise ValueError('Mismatched experiment')
        out['full' if cap is None else str(cap)] = dict(coverage=src, **consistent(r,base))
    return out


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path)
    p.add_argument('directory',type=Path)
    p.add_argument('out',type=Path)
    args = p.parse_args()
    result = compare(args.folder,args.directory)
    with args.out.open('x') as out:
        json.dump(result,out,allow_nan=False,indent=2)
        out.write('\n')

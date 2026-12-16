"""Table II place-recognition replay. Scores frozen before applying GT filters."""
import argparse
import json
from pathlib import Path

import numpy as np

from full_data import file_hash, write
from full_rescue import Bank
from graph_blind20 import read_predictions, registration, variants
from graph_cycle20 import _pool
from graph_rules19 import models, seed_arms, transform
from graph_score20 import reference
from paired_metrics import place_auc


BASELINES = Path(__file__).resolve().parents[1] / 'baselines'
E18 = BASELINES / 'object-guided-kimera-rescue-20261216/summary.json'
E19 = BASELINES / 'object-guided-kimera-heading-20261216/summary.json'
E20 = BASELINES / 'object-guided-kimera-crosscheck-20261216/reverse.json'


def combine(near, street, graph):
    """Keep the original complete pose and its own score, not the most votes."""
    return {**graph, **street, **near}


def predictions(bank, job, flags, folder, structure, neighbours, work):
    """Keys index the full canonical pair list, never the supplied-pair cohort."""
    graph, _ = models(folder, bank, 'flat')
    pool = _pool(bank, job, folder)
    rigid = {}
    for i, row in graph.items():
        a, b = bank.keys[i]
        lane = bank.centres[a]['name'], bank.centres[b]['name']
        if pool[lane].get((a, b), {}).get('margin'):
            rigid[i] = transform(row), row[5]

    e18 = seed_arms(bank, flags, structure, neighbours)['e18']
    with np.load(job/'results/layout.npz', allow_pickle=False) as data:
        counts = data['pre_gate_n']
        previous = {i: (pose, counts[i]) for i, pose in e18.items()}
    # Keep E20's iteration order too; it affects the last bit of aggregate RMSE.
    margin = previous.copy()
    for idx, entry in rigid.items():
        margin.setdefault(idx, entry)
    arms = {'margin': margin, 'graph_only': rigid}
    for prefix, radius in [('near', 15), ('street', 30)]:
        raw = read_predictions(work/(prefix+'.npz'), bank, radius, work/'corners.npz')
        for mode, fits in variants(raw).items():
            if mode in ('raw', 'strong', 'adaptive'):
                arms[prefix+'_'+mode] = {i: (r[0], r[2]) for i, r in fits.items()}
    for mode in ('raw', 'strong', 'adaptive'):
        near, street = arms['near_'+mode], arms['street_'+mode]
        arms['nested_'+mode] = combine(near, street, {})
        arms['nested_graph_'+mode] = combine(near, street, rigid)
    return arms


def vote_matrix(ev, estimates):
    counts = np.zeros_like(ev.dist)
    for idx, (_, n) in estimates.items():
        if not np.isfinite(n) or n < 1 or n != int(n):
            raise ValueError('Expected positive integer support per returned pose')
        a, b = ev.pairs[idx]
        if a in ev.index and b in ev.index:
            i, j = ev.index[a], ev.index[b]
            counts[i, j] = counts[j, i] = n
    return counts


def positive_hits(ev, counts, estimates, all_gallery=False):
    """Audit the actual positive top-1 choices; invert canonical pose if needed."""
    keep = np.flatnonzero((ev.dist < 10.).any(axis=1))
    gallery = np.arange(len(counts)) if all_gallery else keep
    keys = list(ev.known)
    result = dict(positive=0, places=0, poses=0, above_sweep=0)
    for i in keep:
        allowed = gallery[np.isfinite(ev.dist[i, gallery])]
        j = allowed[counts[i, allowed].argmax()]
        if not counts[i, j]:
            continue
        result['positive'] += 1
        result['places'] += int(ev.dist[i, j] < 30.)
        result['above_sweep'] += int(counts[i, j] > 20.)
        a, b = keys[i], keys[j]
        if (a, b) in ev.rows:
            T = estimates[ev.rows[a, b]][0]
        else:
            T = np.linalg.inv(estimates[ev.rows[b, a]][0])
        result['poses'] += int(ev.judge(a, b, T)['ok'])
    return result


def evaluate(job, flags, folder, structure, neighbours, depth, work, labels,
             upstream=None):
    bank = Bank(job)
    arms = predictions(bank, job, flags, folder, structure, neighbours, work)
    # Validate the sealed cohort and predictions against the E17–20 reports.
    ev, _ = reference(bank, job, flags, folder, structure, neighbours, depth,
                      labels, E18, E19)
    expected = json.loads(E20.read_bytes())
    paths = [work/f for f in ('corners.npz', 'near.npz', 'street.npz')] + [E19]
    if {p.name: file_hash(p) for p in paths} != expected['inputs']:
        raise ValueError('E20 input changed')
    checked = registration(ev, bank, {
        k: {i: T for i, (T, _) in v.items()} for k, v in arms.items()})

    result = {}
    for name, estimates in arms.items():
        if checked[name] != expected['given'][name]:
            raise ValueError('Changed registration: '+name)
        counts = vote_matrix(ev, estimates)
        p = place_auc(ev.dist, counts)
        if upstream:
            upstream(ev, counts, p)
        p['top'] = positive_hits(ev, counts, estimates)
        p['all_gallery_top'] = positive_hits(ev, counts, estimates, True)
        if (p['top']['positive'] != p['sweep'][1]['accepted'] or
                p['top']['places'] != p['sweep'][1]['correct']):
            raise ValueError('Mismatched top-1 sweep')
        p['given_correct'] = checked[name]['correct']
        p['archive'] = checked[name]['archive']['estimates']
        p['unknown'] = checked[name]['archive']['unknown']
        result[name] = p
    return dict(e20_sha256=file_hash(E20), centres=len(bank.centres),
                labelled=len(ev.known), given=len(ev.ids), pairs=len(bank.keys),
                labelled_pairs=len(ev.allowed), place=result)


def main(upstream=None):
    cli = argparse.ArgumentParser(description=__doc__)
    for arg in ('job', 'flags', 'folder', 'structure', 'neighbours', 'depth', 'work', 'labels'):
        cli.add_argument(arg, type=Path)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', type=Path)
    mode.add_argument('--out', type=Path)
    args = vars(cli.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = evaluate(**args, upstream=upstream)
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('E21 place aggregate changed')
    else:
        write(out, result)
    for name, data in result['place'].items():
        print(name, data['auc'], data['positive_only_auc'], data['top'])


if __name__ == '__main__':
    main()

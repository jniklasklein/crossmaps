"""E20. Pair-by-pair checks on the sealed E19 graph solver; score afterwards."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from full_data import file_hash, write
from full_rescue import Bank
from full_score import Evaluation
from graph_rules19 import graph_arms, models, quality, seed_arms
from graph_score19 import given_scores, replay
from summarize_full import audit


def decisions(bank, folder, surface, texture, depth):
    rows, _ = models(folder, bank, 'flat')
    ids = np.array([i for i, row in rows.items() if quality(row)])
    with np.load(surface, allow_pickle=False) as s, np.load(texture, allow_pickle=False) as t:
        for x in (s,t):
            if (not np.array_equal(x['indices'], ids)
                    or json.loads(x['hashes'].item()) != bank.hashes
                    or x['flat'].item() != file_hash(folder/'flat.npz')):
                raise ValueError('Different graph decisions')
        if (s['depth'].item() != file_hash(depth) or t['flags'].shape != (len(ids),2)
                or t['flags'].dtype != bool or any(s[k].dtype != bool or s[k].shape != ids.shape
                                                  for k in ('flags','no_contrast','no_free'))):
            raise ValueError('Wrong cache or witness format')
        v = s['flags']
        p, loose = t['flags'].T
        return {name:set(ids[keep]) for name,keep in {
            'surface':v, 'no_rivals':s['no_contrast'], 'no_free':s['no_free'],
            'texture':p, 'loose':loose, 'either':p|v, 'both':p&v}.items()}


def checked(base, raw, selected):
    """Preserve the previous decision even with conflicting new evidence."""
    return {**base, **{i:raw[i] for i in selected if i not in base}}


def reference(bank, job, flags, folder, structure, neighbours, depth, labels, baseline, previous):
    # Eligibility and reference poses enter only after freezing the decisions.
    old, _, _, _, hashes = audit(job)
    e18 = json.loads(baseline.read_bytes())
    ref = json.loads(previous.read_bytes())
    if (hashes != e18['inputs'] or any(file_hash(flags/(k+'.npz')) != v
                                      for k,v in e18['flags'].items())):
        raise ValueError('Different E18 archives')
    files = [structure, neighbours, depth, baseline] + [
        folder/(k+'.npz') for k in ('flat','local','regional','context','untyped')]
    if {p.name:file_hash(p) for p in files} != ref['inputs']:
        raise ValueError('Different E19 archives')

    ev = Evaluation(job/'data', labels, job/'results/pairs.json')
    if ev.pairs != bank.keys or ev.cohort != old['cohort']:
        raise ValueError('Changed cohort')
    return ev, ref


def evaluate(job, flags, folder, structure, neighbours, depth, labels, baseline,
             previous, surface, texture):
    cv2.setNumThreads(1)
    bank = Bank(job)
    arms = seed_arms(bank, flags, structure, neighbours)
    sources, scores = graph_arms(bank, job, folder, arms, depth)
    controls = ('e18', 'margin', 'flat_quality')
    arms = {k:arms[k] for k in controls}
    for name, keep in decisions(bank, folder, surface, texture, depth).items():
        arms[name] = checked(arms['margin'], arms['flat_quality'], keep)
        sources[name], scores[name] = sources['flat'], scores['flat']

    ev, ref = reference(bank, job, flags, folder, structure, neighbours, depth, labels, baseline, previous)
    given = given_scores(bank, ev, arms, sources)
    blind = replay(bank, ev, job, arms, sources, scores)
    for k in controls:
        if (given[k] != ref['given'][k] or
                any(data[key] != ref['blind'][rank][key] for rank,data in blind.items()
                    for key in (k,k+'_request') if key in data)):
            raise ValueError('Control did not reproduce: '+k)
    return dict(inputs={p.name:file_hash(p) for p in (previous,surface,texture)},
                given=given, blind=blind)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','flags','folder','structure','neighbours','depth','labels',
                'baseline','previous','surface','texture'):
        p.add_argument(key, type=Path)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--check',type=Path)
    g.add_argument('--out',type=Path)
    args = vars(p.parse_args())
    out, check = args.pop('out'), args.pop('check')
    result = evaluate(**args)
    if check:
        if result != json.loads(check.read_bytes()):
            raise ValueError('Different aggregate')
        print('Reproduced E18, E19 and E20.')
    else:
        write(out,result)
        print('Scored', len(result['given']), 'variants, earlier controls reproduced.')

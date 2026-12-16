"""Condensed, deterministic E25 evidence. No per-image data in the brief."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from graph_cycle20 import cycle_errors, COS_ANGLE, DISTANCE
from graph_match25 import load_runs
from full_data import file_hash, write
from paired_prepare import ORDER


def attrition(root):
    """What happened to the exact nominal proofs? Do not accept new ones."""
    models = [json.loads((root/(a+'-frozen.json')).read_bytes()) for a in ('raw','online')]
    left, right = models
    if left['order'] != right['order']:
        raise ValueError('Different comparisons')
    _, frames = load_runs(root.parent, received=root.name=='received')
    signature = lambda e: (e['earlier'],e['now'],e['channel'])
    kept = {signature(e) for e in right['events']}
    counts = Counter()
    for e in left['events']:
        a,b,c = signature(e)
        if (a,b,c) in kept:
            counts['retained'] += 1
            continue
        rows = [right['rows'][i] for i in (a,b)]
        if any(not r[c] for r in rows):
            counts['lost_fit'] += 1
            continue
        if c=='texture' and any(np.linalg.norm(np.asarray(r[c]['T'])[:2,3])>10. for r in rows):
            counts['range'] += 1
            continue
        motions, points = [], []
        for r in rows:
            q,k = [frames[x] for x in r['keys']]
            motions.append(k['level'] @ np.linalg.inv(r[c]['T']) @ np.linalg.inv(q['level']))
            points.append([x['camera'][:,3] for x in (q,k)])
        M,N = motions
        _, diff = cycle_errors(M,N,*np.array(points).transpose(1,0,2))
        if np.trace(M[:3,:3].T @ N[:3,:3]) < 1+2*COS_ANGLE:
            counts['rotation'] += 1
        elif diff > DISTANCE:
            counts['translation'] += 1
        else:
            counts['support_or_view'] += 1
    counts['new'] = len(kept)-counts['retained']
    return dict(counts)


def report(job):
    ledger = dict(bags={n:json.loads((job/'raw'/n/'manifest.json').read_bytes())['bag_sha256']
                       for n in ORDER})
    for folder in ('received','results'):
        root = job/folder
        score, audit, geom = [json.loads((root/(key+'.json')).read_bytes())
                              for key in ('score','audit','rgbd')]
        assert all(d['frozen'] == score['hashes']['raw' if d['raw'] else 'online'] for d in audit)
        assert score['rgbd'] == file_hash(root/'rgbd.json')
        assert score['requests'] == file_hash(root/'blind.json')
        score['prefixes'] = audit
        score['nominal_to_corrected'] = attrition(root)
        score['image_checks'] = {k:geom[k] for k in ('checks','new_checks','reused_checks',
                                                     'dropped_checks','reasons') if k in geom}
        for key in ('online','raw','split'):
            data = score[key]
            proof = data.pop('proof_details')
            data['direct_pairs'] = len(set(tuple(sorted(p['lane'])) for p in proof))
            data['channels'] = dict(Counter(p['channel'] for p in proof))
            data['incorrect'] = [p for p in proof if p['ok'] is not True]
            data['first_details'] = [{k:v for k,v in p.items() if k not in ('keys','errors')}
                                     for p in data['first_details']]
        ledger[folder] = score
    return ledger


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    opt = cli.add_mutually_exclusive_group(required=True)
    opt.add_argument('--out',type=Path)
    opt.add_argument('--check',type=Path)
    args = cli.parse_args()
    result = report(args.job)
    if args.check:
        if result != json.loads(args.check.read_bytes()):
            raise ValueError('Different E25 run or result')
        print('E25 report matches')
    else:
        write(args.out,result)

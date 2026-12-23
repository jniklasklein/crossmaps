"""Compact E36 evidence for the research record. Never package member geometry."""
import argparse
from hashlib import sha256
from pathlib import Path

import identity_replay36 as replay
import part_audit31 as io


def edges(groups):
    return {tuple(tuple(k) for k in pair['pair']) for obj in groups for pair in obj['links']}


def report(root):
    scores = io._read(root/'scores.json')
    index = io._read(root/'seal.json',scores['seal'])
    if index['code'] != replay.sources() or set(index['recordings']) != set(replay.NAMES):
        raise ValueError('Different inference or inventory')
    results = {}
    for scene, digest in index['recordings'].items():
        folder = root/scene
        runs = io._read(folder/'seal.json',digest)
        for arm in replay.ARMS:
            data = io._read(folder/(arm+'.json'),runs['hashes'][arm])
            primary, extended = data['entities'],data['memory']
            if extended[:len(primary)] != primary:
                raise ValueError('Recovery displaced existing members')
            counts = results.setdefault(arm,dict(preserved_ids=0, preserved_links=0, extra_links=0))
            counts['preserved_ids'] += len(primary)
            counts['preserved_links'] += len(edges(primary))
            counts['extra_links'] += len(edges(extended) - edges(primary))
    # Keep pooled counts per arm, physical names for the inspected method,
    # and per-drive coverage for paired comparisons, not individual handles.
    drives = {}
    for name,row in scores['scenes'].items():
        if io.cohort(name)=='maze':
            drives[name] = {k:v['coverage']['object'] for k,v in row['GC'].items()}
    cohorts = scores['cohorts']
    for arm,methods in cohorts['maze'].items():
        for data in methods.values():
            if arm!='GC':
                data.pop('names')
    return dict(seal=scores['seal'],score_hash=sha256((root/'scores.json').read_bytes()).hexdigest(),
                code=scores['code'],cohorts=cohorts,coverage=drives,retention=results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root',type=Path)
    cli.add_argument('file',type=Path)
    cli.add_argument('--check',action='store_true')
    args = cli.parse_args()
    doc = report(args.root)
    if args.check:
        if io._encode(doc) != args.file.read_bytes():
            raise ValueError('Changed E36 evidence')
    else:
        args.file.parent.mkdir(exist_ok=True,parents=True)
        io._write(args.file,doc)

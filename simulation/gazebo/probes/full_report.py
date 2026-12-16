"""Audit an E17 score before reporting. Never rank excerpts against a whole corpus."""
import argparse
from collections import Counter
import json
from pathlib import Path

from full_data import file_hash, write
from full_runner import sealed
from paired_prepare import ORDER


def load(path):
    return json.loads(path.read_bytes())


def compact(result):
    cohort = result['cohort']
    eligible = cohort['selected']
    groups = {c['key']: n for n,r in cohort['runs'].items() for c in r['centres']}
    totals = Counter(tuple(groups[k] for k in pair['keys']) for pair in eligible)
    expected = [p['keys'] for p in eligible]
    methods = {}
    for method, row in result['registration'].items():
        if [r['keys'] for r in row['rows']] != expected:
            raise ValueError(f'Inconsistent pair ordering: {method}')
        hits = [r for r in row['rows'] if r['ok']]
        misses = sum(r['m'] is None for r in row['rows'])
        if (len(hits) != row['correct'] or misses != row['missed']
                or len(hits) + row['wrong'] + misses != len(expected)):
            raise ValueError(f'Inconsistent denominator: {method}')
        pr = result['place'].get(method, {})
        wins = Counter(tuple(groups[k] for k in r['keys']) for r in hits)
        methods[method] = dict(
            **{k:v for k,v in row.items() if k != 'rows'},
            per_route_pair={'/'.join(k):[wins[k],n] for k,n in totals.items()},
            pr={k:v for k,v in pr.items() if k != 'sweep'})
    ranks = result['ranking']
    return dict(pilot=result['pilot'], centres=len(groups),
                unknown_centres=sum(not c['labelled'] for r in cohort['runs'].values()
                                    for c in r['centres']),
                samples=sum(r['samples'] for r in cohort['runs'].values()),
                cumulative_m=sum(r['path_m'] for r in cohort['runs'].values()),
                cross_drive_pairs=cohort['total'], unknown_pairs=cohort['unknown'],
                eligible=len(expected), contributing_drive_pairs=len(totals),
                exact_heading_boundaries=sum(p['yaw'] in (60.,120.) for p in eligible),
                registration=methods, queries=ranks['queries'],
                ranking={k:{i:v for i,v in row.items() if i!='ranks'}
                         for k,row in ranks['scores'].items()},
                decisions=result['decisions'], archives=result['archives'])


def report(job, path):
    result = load(path)
    if result['pilot'] or set(result['cohort']['runs']) != set(ORDER):
        raise ValueError('Not a six-drive result')
    native = 'native_roman' in result['registration']
    if native != ('native.npz' in result['hashes']):
        raise ValueError('Missing ROMAN provenance')
    for key, value in result['hashes'].items():
        if file_hash(path.parent/key) != value:
            raise ValueError('Input changed: ' + key)
    recorded = {}
    for name in ORDER:
        manifest = job/'raw'/name/'manifest.json'
        observed = sealed(manifest,name)
        raw = load(manifest)
        folder = job/'data'/name
        run = load(folder/'index.json')
        if (run['diagnostic']['raw_manifest'] != observed
                or run['sha256'] != result['cohort']['runs'][name]['sha256']
                or run['motion_hash'] != file_hash(folder/'motion.npz')
                or run['samples'] + run['diagnostic']['leading']
                   + run['diagnostic']['trailing'] != raw['samples']):
            raise ValueError('Recording or motion mismatch: '+name)
        maps = {}
        for source in (['data','native'] if native else ['data']):
            f = job/source/name
            stats = load(f/'features.json')
            bank = load(f/'landmarks.json')
            if (file_hash(f/'landmarks.json') != stats['maps']
                    or set(bank) != {c['key'] for c in run['centres']}):
                raise ValueError('Centre/key mismatch: '+name)
            maps[source] = dict(tracks=stats['valid'],
                                empty_centres=sum(not objects for objects in bank.values()))
        recorded[name] = dict(bag_bytes=raw['bag_bytes'], bag_sha256=raw['bag_sha256'],
                              manifest=observed, motion_hash=run['motion_hash'],
                              omitted_bins=len(raw['missing_bins']), poses=run['diagnostic'],
                              samples=run['samples'], centres=len(run['centres']), maps=maps)
    return dict(**compact(result), recordings=recorded,
                status='with native ROMAN' if native else 'before native ROMAN',
                score_sha256=file_hash(path))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('job','score','out'):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    summary = report(args.job,args.score)
    write(args.out, summary)
    print(summary['status'], summary['samples'], 'frames,', summary['eligible'], 'eligible pairs')
    for key, row in summary['registration'].items():
        print(key, row['correct'], row['wrong'], row['missed'], row['bins']['macro'])

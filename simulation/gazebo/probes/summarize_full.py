"""Audit the sealed E17 CrossMaps-only job and emit aggregates, never recordings or IDs."""
import argparse
from collections import Counter
from hashlib import sha256
from itertools import permutations
import json
from math import isclose
from pathlib import Path
from statistics import median


def check(ok, label):
    if not ok:
        raise ValueError(f'Inconsistent E17 evidence: {label}')


def read(path):
    return json.loads(path.read_bytes())


def audit(job):
    folder = job / 'results'
    score, report, combined, final = (read(folder / (k + '.json'))
                                      for k in ('score', 'summary', 'combined', 'combined-score'))
    runs = score['cohort']['runs']
    check(not score['pilot'] and not report['pilot'] and report['status'] == 'before native ROMAN'
          and len(runs) == 6 and all(r['local'] == 'wheel+IMU' for r in runs.values()), 'scope')
    markers = {k: folder / (k + '.json') for k in ('cohort', 'images', 'blind', 'score',
                                                   'summary', 'combined', 'combined-score')}
    markers.update(layout=folder / 'layout.npz', semantic=folder / 'semantic.npz')
    for drive in runs:
        markers['data-' + drive] = job / 'data' / drive / 'index.json'
        markers['features-' + drive] = job / 'data' / drive / 'features.json'
    hashes = {}
    for key, path in markers.items():
        state = read(job / 'state' / (key + '.json'))
        digest = sha256(path.read_bytes()).hexdigest()
        check(state['name'] == key and state['state'] == 'done' and state['digest'] == digest, key)
        if path.parent == folder:
            hashes[path.name] = digest
    hashes['pairs.json'] = sha256((folder / 'pairs.json').read_bytes()).hexdigest()
    check(score['hashes'] == {k: hashes[k] for k in ('pairs.json', 'blind.json', 'images.json',
                                                    'layout.npz', 'semantic.npz')}
          and combined['hashes'] == {k: hashes[k] for k in ('blind.json', 'layout.npz')}
          and report['score_sha256'] == hashes['score.json']
          and final['combined'] == hashes['combined.json'], 'report hashes')
    check(read(folder / 'cohort.json') == score['cohort']
          and read(folder / 'pairs.json') == [r['keys'] for r in score['cohort']['selected']],
          'given pairs')
    check(report['eligible'] == len(score['cohort']['selected'])
          and report['queries'] == score['ranking']['queries']
          and report['decisions'] == score['decisions']
          and all(report['registration'][name][k] == value for name, result in score['registration'].items()
                  for k, value in result.items() if k != 'rows'), 'summary vs score')
    lanes = combined['links']
    check([(r['query'], r['peer']) for r in lanes] == list(permutations(runs, 2))
          and [r['order'] for r in lanes] == [r['order'] for r in read(folder / 'blind.json')['links']],
          'directed request schedule')
    return score, report, combined, final, hashes


def registration(result, pairs):
    rows = result['rows']
    check([(r['keys'], r['yaw']) for r in rows] == [(p['keys'], p['yaw']) for p in pairs],
          'registration denominator')
    hits = [r for r in rows if r['ok']]
    missed = sum(r['m'] is None for r in rows)
    check(all(r['ok'] == (r['m'] is not None and r['m'] <= 1 and r['deg'] <= 5) for r in rows)
          and result['correct'] == len(hits) and result['missed'] == missed
          and result['wrong'] == len(rows) - missed - len(hits)
          and result['strict'] == sum(r['m'] <= .1 for r in hits), 'pose grades')
    bins = result['bins']
    rates, passed = [], []
    for key, lo in zip(('same', 'cross', 'opposite'), (0, 60, 120)):
        group = [r for r in rows if lo <= r['yaw'] <= lo + 60]
        n = sum(r['ok'] for r in group)
        check(len(group) == bins[key]['total'] and n == bins[key]['passed'], 'heading counts')
        passed.append(n)
        if group:
            rates.append(n / len(group))
    check(isclose(bins['macro'], sum(rates) / 3, rel_tol=1e-14)
          if len(rates) == 3 else bins['macro'] is None, 'heading mean')
    return dict(correct=len(hits), wrong=result['wrong'], missed=missed,
                strict=result['strict'], passed=passed, macro=bins['macro'])


def ranking(data):
    def hits(row, limit):
        return {key for key, r in row['ranks'].items() if 0 < r <= limit}

    scores = data['scores']
    control = hits(scores['global'], 5)
    out = {}
    for name in ('global', 'segments', 'objects', 'graph', 'dual'):
        row = scores[name]
        check(row['ranks'].keys() == scores['global']['ranks'].keys()
              and len(row['ranks']) == data['queries']
              and row['hits'] == [len(hits(row, k)) for k in (1, 5, 10)], 'retrieval counts')
        top = hits(row, 5)
        out[name] = dict(hits=row['hits'], gained_at5=len(top - control),
                         lost_at5=len(control - top), layout_at5=row['correct_pose_in_first5']['layout'])
    return out


def blind_counts(combined, final):
    lanes, out = combined['links'], {}
    for mode in ('global', 'dual'):
        orders = [r['order'][mode] for r in lanes]
        per_query = Counter((lane['peer'], q) for lane in lanes for q, _ in lane['order'][mode])
        check(set(per_query.values()) == {2}, 'two requests per query per peer')
        queries = len(per_query)
        requests = sum(map(len, orders))
        for stage in ('visual', 'layout', 'refined', 'context'):
            key = mode + '_' + stage
            row = final['blind'][key]
            events = [r for r in lanes if r['support'][mode][stage]]
            check(requests == row['requests'] and queries == row['queries']
                  and len(events) == sum(row.get('first_' + k, 0) for k in ('correct', 'wrong', 'unknown'))
                  and row['first_none'] == len(lanes) - len(events), key)
            route_pairs = {frozenset((r['query'], r['peer'])) for r in events}
            out[key] = dict({'correct': 0, 'wrong': 0, 'unknown': 0, 'veto': 0,
                             'first_correct': 0, 'first_wrong': 0, 'first_unknown': 0},
                            **row, unordered_with_support=len(route_pairs))
    return out


def summarize(job):
    score, report, combined, final, hashes = audit(job)
    cohort = score['cohort']
    pairs = cohort['selected']
    tracks = {c['key']: c['tracks'] for r in cohort['runs'].values() for c in r['centres']}
    few = {i for i, p in enumerate(pairs) if min(tracks[k] for k in p['keys']) < 5}
    methods = dict(score['registration'], refined=final['refined'])
    results = {name: registration(result, pairs) for name, result in methods.items()}
    for name in ('layout', 'refined'):
        hits = [r for r in methods[name]['rows'] if r['ok']]
        if hits:
            results[name].update(median_m=median(r['m'] for r in hits),
                                 median_deg=median(r['deg'] for r in hits))
    raw = methods['pre_gate']['rows']
    check(all(methods['layout']['rows'][i]['m'] is None for i in few), 'minimum assignments')
    coverage = dict(empty_centres=sum(n == 0 for n in tracks.values()),
                    both_nonempty=sum(p['nonempty'] for p in pairs), too_few=len(few),
                    common_with_direct=sum(a['ok'] and b['ok'] for a, b in
                                           zip(methods['layout']['rows'], methods['direct']['rows'])),
                    too_few_raw_correct=sum(raw[i]['ok'] for i in few),
                    too_few_raw_wrong=sum(raw[i]['m'] is not None and not raw[i]['ok'] for i in few))
    changed = {tuple(r['keys']) for r in combined['layout'] if r['dense'] is not None}
    check(len(changed) == final['replacements'] and len(combined['layout']) == final['layout_outputs'],
          'dense replacement count')
    dense = {k: final[k] for k in ('layout_outputs', 'replacements', 'reasons', 'gained', 'lost')}
    dense['eligible_replacements'] = sum(tuple(p['keys']) in changed for p in pairs)
    for threshold, prefix in ((1, ''), (.1, 'strict_')):
        before, after = ({i for i, r in enumerate(methods[k]['rows']) if r['ok'] and r['m'] <= threshold}
                         for k in ('layout', 'refined'))
        if not prefix:
            check(len(after - before) == dense['gained'] and len(before - after) == dense['lost'],
                  'paired refinement')
        dense[prefix + 'gained'], dense[prefix + 'lost'] = len(after - before), len(before - after)
    counts = {k: report[k] for k in ('samples', 'cumulative_m', 'centres', 'unknown_centres',
                                    'cross_drive_pairs', 'unknown_pairs', 'eligible',
                                    'contributing_drive_pairs', 'exact_heading_boundaries', 'queries')}
    records = report['recordings'].values()
    counts.update(drives=len(cohort['runs']), directions=len(combined['links']), near=cohort['near'],
                  headings=[methods['layout']['bins'][k]['total'] for k in ('same', 'cross', 'opposite')],
                  omitted_bins=sum(r['omitted_bins'] for r in records),
                  leading=sum(r['poses']['leading'] for r in records),
                  trailing=sum(r['poses']['trailing'] for r in records))
    place = {name: {k: v for k, v in row.items() if k != 'sweep'}
             for name, row in score['place'].items()}
    promotions = {name: dict({'fit_wrong': 0, 'fit_unknown': 0, 'wrong': 0, 'unknown': 0}, **row)
                  for name, row in score['decisions'].items()}
    return dict(counts=counts, layout_coverage=coverage, registration=results, dense=dense,
                place=place, ranking=ranking(score['ranking']), single_frame_promotions=promotions,
                blind=blind_counts(combined, final), sha256=hashes)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('job', type=Path)
    parser.add_argument('--check', type=Path, help='Compare against a saved aggregate')
    args = parser.parse_args()
    result = summarize(args.job)
    if args.check:
        check(result == read(args.check), 'saved aggregate')
        print('E17 full-drive aggregate matches the sealed job.')
    else:
        print(json.dumps(result, indent=2, allow_nan=False))

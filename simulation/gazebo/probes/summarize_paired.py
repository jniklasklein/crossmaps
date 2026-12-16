"""Audit E16 saved results or regenerate the compact comparison without a GPU."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from paired_metrics import heading_bins


def read(folder, file):
    return json.loads((folder/file).read_bytes())


def neighbours(cohort):
    out = {}
    for pair in cohort['selected']:
        a, b = pair['keys']
        out.setdefault(a, set()).add(b)
        out.setdefault(b, set()).add(a)
    return out


def recall(cohort, retrieval, registration):
    known = {c['key']: c for run in cohort['runs'].values() for c in run['centres']}
    if (set(retrieval['hits']) != set(known) or
            retrieval['inputs'] != {n: v['sha256'] for n, v in cohort['runs'].items()}):
        raise ValueError('Mismatched retrieval cohort')
    # No GT filtering of the gallery. An unlabelled candidate consumes rank.
    targets = neighbours(cohort)
    # This is an upper bound on what a selector could obtain from each
    # shortlist. It does NOT choose the correct hypothesis using labels.
    accepted = {method: {frozenset(r['keys']) for r in result['rows'] if r['ok']}
                for method, result in registration.items() if method != 'sg_direction'}
    scores = {}
    for mode in ('global', 'segments', 'objects', 'graph'):
        ranks = {}
        supported = dict.fromkeys(accepted, 0)
        for key, positive in targets.items():
            top = retrieval['hits'][key][mode]
            if (not set(top) <= set(known) or len(top) != len(set(top)) or len(top) > 10 or
                    any(t.rsplit('_', 1)[0] == key.rsplit('_', 1)[0] for t in top)):
                raise ValueError('Invalid ranked target')
            ranks[key] = next((i+1 for i, t in enumerate(top) if t in positive), 0)
            shortlist = {frozenset((key, t)) for t in top[:5]}
            for name, pairs in accepted.items():
                supported[name] += bool(shortlist & pairs)
        hits = [sum(0 < r <= k for r in ranks.values()) for k in (1, 5, 10)]
        scores[mode] = dict(hits=hits, correct_pose_in_first5=supported, ranks=ranks)
    return dict(queries=len(targets), scores=scores)


def summary(folder):
    score = read(folder, 'score.json')
    for file, digest in score['checksums'].items():
        if sha256((folder/file).read_bytes()).hexdigest() != digest:
            raise ValueError('Changed evidence: ' + file)
    cohort = read(folder, 'cohort.json')
    scores = score['scores']
    ids = read(folder, 'pairs.json')
    if ids != [r['keys'] for r in cohort['selected']]:
        raise ValueError('Wrong denominator')
    for method, result in scores.items():
        rows = result['rows']
        if ([r['keys'] for r in rows] != ids or result['bins'] != heading_bins(rows)
                or sum(r['m'] is not None for r in rows) != result['estimates']
                or any(r['ok'] != (r['m'] is not None and r['m'] <= 1 and r['deg'] <= 5) for r in rows)
                or result['strict'] != sum(r['ok'] and r['m'] <= .1 for r in rows)):
            raise ValueError('Changed outcomes for ' + method)
    tracks = {c['key']: c['tracks'] for r in cohort['runs'].values() for c in r['centres']}
    evidence = read(folder, 'retrieval.json')
    layout = scores['layout']['rows']
    info = {}
    for method, result in scores.items():
        wins = [int(r['ok'])-int(t['ok']) for r, t in zip(layout, result['rows'])]
        info[method] = dict(correct=result['bins']['all']['passed'], returned=result['estimates'],
                            strict=result['strict'], macro=result['bins']['macro'],
                            per_bin=[result['bins'][k]['passed'] for k in ('same','cross','opposite')],
                            layout_only=wins.count(1), other_only=wins.count(-1))
    discovery = recall(cohort, evidence, scores)
    zero = set(score['retrieval']['layout']['zero_keys']) & set(neighbours(cohort))
    discovery['no_layout_vote'] = len(zero)
    baseline = discovery['scores']['global']['ranks']
    for mode in discovery['scores'].values():
        hits = {key for key, rank in mode['ranks'].items() if 0 < rank <= 5}
        control = {key for key, rank in baseline.items() if 0 < rank <= 5}
        mode.update(zero_hits_at5=len(zero & hits), gained_at5=len(hits - control),
                    lost_at5=len(control - hits))
    return dict(pairs=len(ids), too_few={str(k): sum(min(tracks[i], tracks[j]) < k for i, j in ids)
                                        for k in (3, 5)}, registration=info,
                place={k: {x: y for x, y in v.items() if x not in ('sweep', 'zero_keys')}
                       for k, v in score['retrieval'].items()},
                ranking=discovery,
                max_bytes={k: max(t['bytes'] for t in read(folder, k+'.json')['traffic'])
                           for k in ('images', 'objects')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder', type=Path)
    cli.add_argument('--save', action='store_true')
    args = cli.parse_args()
    result = summary(args.folder)
    if args.save:
        with (args.folder/'summary.json').open('x') as stream:
            json.dump(result, stream, indent=2, allow_nan=False)
            stream.write('\n')
    elif read(args.folder, 'summary.json') != result:
        raise ValueError('Summary changed')
    for s in result['ranking']['scores'].values():
        del s['ranks']
    print(json.dumps(result, indent=2))

"""Score immutable, canonical E26 matrices. Never feeds streaming inference.

Counts = support of the returned pose, except that an official third-party
matcher may score place association even if the pose solve subsequently fails.
Translation errors are not invariant to inversion; grade canonical B -> A.
"""
import argparse
from collections import Counter
import csv
from itertools import groupby
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from full_data import file_hash, write
from graph_match25 import load_runs, requests
from graph_metrics26_bank import FAMILIES, hashes, pairs_of
from graph_place21 import positive_hits
from graph_reverse20 import upright_check
from graph_search25 import SPACE, _GlobalIndex
from kimera_score import reference
from paired_metrics import eligible, grade, gravity, heading_bins, place_auc
from paired_prepare import ORDER


def load_mat(path, pairs):
    with np.load(path, allow_pickle=False) as mat:
        if not np.array_equal(mat['keys'], np.asarray(pairs)):
            raise ValueError(f'Unexpected matrix order/size in {path}')
        count, T = mat['count'], mat['T']
    n = len(pairs)
    if (count.shape != (n,) or T.shape != (n, 4, 4) or not np.isfinite(count).all()
            or np.any(count < 0) or not np.array_equal(count, np.floor(count))):
        raise ValueError('Bad support counts or transform shape')
    valid = np.isfinite(T).all(axis=(1, 2))
    if (not np.isnan(T[~valid]).all() or (valid & (count == 0)).any()
            or not np.allclose(T[valid, 3], [0, 0, 0, 1])
            or not np.allclose(np.linalg.det(T[valid, :3, :3]), 1., atol=1e-5)
            or not np.allclose(T[valid, :3, :3].transpose(0, 2, 1) @ T[valid, :3, :3],
                               np.eye(3), atol=1e-5)):
        raise ValueError('Expected proper transforms or all NaN on abstention')
    return count, T


def fallback(*arms):
    """Fixed order, no label choice and no pooling scores between channels."""
    count = np.zeros_like(arms[0][0])
    T = np.full_like(arms[0][1], np.nan)
    for c, t in arms:
        take = (count == 0) & (c > 0) & np.isfinite(t).all(axis=(1, 2))
        count[take], T[take] = c[take], t[take]
    return count, T


def audit_rows(pairs, mats, rows, channels):
    """Audit the common orientation. The reverse query is a different solve."""
    reference = {tuple(r['keys']): r for r in rows}
    if len(reference) != len(rows):
        raise ValueError('Repeated directed request')
    common = 0
    for z, pair in enumerate(pairs):
        if pair not in reference:
            continue
        common += 1
        for matrix, key in channels.items():
            count, T = mats[matrix]
            row = reference[pair][key]
            if row:
                if (int(count[z]) != row['count'] or not np.allclose(
                        T[z], row['T'], atol=1e-8, rtol=0.)):
                    raise ValueError(f'Changed directed {key} fit: {pair}')
            elif count[z]:
                raise ValueError(f'Changed directed {key} abstention: {pair}')
    if not common:
        raise ValueError('No common-order requests')
    return common


def ablations(mats):
    texture, local, graph = (mats[k] for k in FAMILIES)
    c, t = texture
    strong = np.where(c >= 8, c, 0), np.where((c >= 8)[:, None, None], t, np.nan)
    return dict(strong=strong, **mats, layout=fallback(local, graph),
                cascade=fallback(texture, local, graph))


def closure_ranks(events, descriptors, names):
    """Same online whole-image index as E25; keep every query-time rank."""
    peers = {n: _GlobalIndex() for n in names}
    for _, batch in groupby(sorted(events), key=lambda e: e[0]):
        now = list(batch)
        for _, name, key in now:
            peers[name].add(dict(id=key, global_descriptor=descriptors[key],
                                 feature_space_id=SPACE))
        for _, name, key in now:
            for other in names:
                if name != other:
                    hits = peers[name].rank(key, peers[other], 'global')
                    for rank, (target, _) in enumerate(hits, 1):
                        yield key, target, rank


def release_ranks(job, frames, pairs):
    src = job/'results/dino.npz'
    if file_hash(src) != json.loads((job/'received/blind.json').read_bytes())['dino_sha256']:
        raise ValueError('Different DINO vectors')
    with np.load(src, allow_pickle=False) as data:
        vectors = dict(data)
    if set(vectors) != set(frames):
        raise ValueError('Incorrect DINO key set')
    events = [(v['elapsed_ns'], v['name'], k) for k, v in frames.items()]
    ranked = list(closure_ranks(events, vectors, ORDER))
    if [(a, b) for a, b, j in ranked if j <= 2] != list(requests(job, frames, received=True)):
        raise ValueError('E25 request mismatch')
    # Simultaneous endpoints allow two directions. Count both requests, but
    # count each physical pair once for the canonical matcher diagnostic.
    first = {}
    for a, b, rank in ranked:
        pair = tuple(sorted((a, b)))
        first[pair] = min(first.get(pair, rank), rank)
    ranks = np.array([first[tuple(sorted(pair))] for pair in pairs])
    return ranks, np.array([r for _, _, r in ranked])


def headings(yaws):
    """Same inclusive bins as the release evaluator, including shared edges."""
    return dict(same=yaws <= 60, cross=(yaws >= 60) & (yaws <= 120),
                opposite=yaws >= 120)


def reach(ev, rankings, statuses, yaws):
    ranks, directional = rankings
    scores = {}
    groups = headings(yaws)
    passed = {arm: np.asarray(rows) == 'ok' for arm, rows in statuses.items()}
    for k in (1, 2, 4, 8, 16, None):
        limit = k or directional.max()
        selected = ranks[ev.ids] <= limit
        eligible = {key: selected & group for key, group in groups.items()}
        scores[str(k or 'all')] = dict(
            requests=int((directional <= limit).sum()),
            pairs=int((ranks <= limit).sum()), eligible=int(selected.sum()),
            correct={arm: int((selected & ok).sum()) for arm, ok in passed.items()},
            cascade_by_heading={key: int((mask & passed['cascade']).sum())
                                for key, mask in eligible.items()},
            **{key: int(mask.sum()) for key, mask in eligible.items()})
    return scores


def cohort(labels, runs, frames, pairs):
    refs = {n: reference(labels/(n+'.csv')) for n in ORDER}
    known = {}
    groups = [runs[n]['ids'] for n in ORDER]
    for group in groups:
        for key in group:
            row = frames[key]
            pose = refs[row['name']].at(row['t'])
            if pose is not None:
                known[key] = gravity(pose)
    index = {k: i for i, k in enumerate(known)}
    dist = np.full((len(index), len(index)), np.nan)
    ids, truth, cross = [], {}, []
    for z, (a, b) in enumerate(pairs):
        if a not in index or b not in index:
            continue
        i, j = index[a], index[b]
        cross.append((z, i, j))
        d = np.linalg.norm(known[a][:3, 3]-known[b][:3, 3])
        dist[i, j] = dist[j, i] = d
        if d <= 10.:
            rel = np.linalg.inv(known[a]) @ known[b]
            if eligible(rel, frames[a]['K'], frames[b]['K']):
                ids.append(z)
                truth[z] = rel
    return SimpleNamespace(
        ids=ids, pairs=pairs, rows={p: i for i, p in enumerate(pairs)}, known=known,
        dist=dist, keys=groups, index=index, cross=np.asarray(cross).T, truth=truth,
        judge=lambda a, b, T: grade(np.linalg.inv(known[a]) @ known[b], T))


def reason(row):
    if row['ok']:
        return 'ok'
    if row['m'] is None:
        return 'miss'
    if row['m'] > 1.:
        return 'both' if row['deg'] > 5. else 'distance'
    return 'rotation'


def landmarks(job, ev, yaws):
    """Evaluator-only audit of local node availability and actual repeatability.

    The availability bounds concern the size of the input only. Testing mutual
    matches under reference motion is a diagnostic, NOT a recall ceiling:
    the estimated transform and the matching criteria can differ.
    """
    records = {w: {} for w in ('near', 'wide')}
    for drive in ORDER:
        with np.load(job/'parts_raw'/(drive+'.npz'), allow_pickle=False) as data:
            labels = json.loads(data['labels'].item())
            for win, group in records.items():
                nodes = data[win+'_nodes']
                offset = 0
                for key, owners, _, _ in labels[win]:
                    group[key] = nodes[offset:offset+len(owners)]
                    offset += len(owners)
                if offset != len(nodes):
                    raise ValueError('Malformed landmark table')

    out = {}
    for win, group in records.items():
        rows = []
        for z in ev.ids:
            a, b = [group[k] for k in ev.pairs[z]]
            count, span = upright_check(a, b, ev.truth[z])
            rows.append((min(len(a), len(b)), count, span))
        available, mutual, span = np.asarray(rows).T
        out[win] = {}
        for key, idx in dict(all=np.ones(len(rows), bool), **headings(yaws)).items():
            out[win][key] = dict(
                total=int(idx.sum()),
                min_three=int(np.sum(idx & (available >= 3))),
                min_five=int(np.sum(idx & (available >= 5))),
                reference_three=int(np.sum(idx & (mutual >= 3))),
                reference_five=int(np.sum(idx & (mutual >= 5))),
                reference_span4=int(np.sum(idx & (span >= 4))))
    return out


def arm_stats(ev, mat, access, check_upstream):
    count, T = mat
    rows = [grade(ev.truth[z], T[z]) for z in ev.ids]
    recall = heading_bins(rows)
    outcomes = [reason(row) for row in rows]
    blind = [r for r, keep in zip(outcomes, access) if keep]
    scores = np.zeros_like(ev.dist)
    z, i, j = ev.cross
    scores[i, j] = scores[j, i] = count[z]
    pr = place_auc(ev.dist, scores)
    if check_upstream:
        from test_graph_place21 import compare_roman
        compare_roman(ev, scores, pr)
    estimates = {z: (T[z], count[z]) for z in np.flatnonzero(count)}
    full = Counter()
    for z, (pose, _) in estimates.items():
        a, b = ev.pairs[z]
        if a in ev.known and b in ev.known:
            full[reason(ev.judge(a, b, pose))] += 1
        else:
            full['unknown'] += 1
    top = positive_hits(ev, scores, estimates)
    if (top['positive'] != pr['sweep'][1]['accepted']
            or top['places'] != pr['sweep'][1]['correct']):
        raise ValueError('inconsistent place scores')
    all_top = positive_hits(ev, scores, estimates, all_gallery=True)
    return dict(heading=recall, outcome=dict(Counter(outcomes)),
                reachable=dict(Counter(blind)), top=top, all_gallery_top=all_top,
                place=pr, supports=len(estimates), all_supported=dict(full),
                solved=int(np.isfinite(T).all(axis=(1, 2)).sum())), outcomes


def complement(left, right, yaws, access):
    a, b = [np.array(x) == 'ok' for x in (left, right)]
    rows = {}
    groups = dict(all=np.ones(len(a), bool), **headings(yaws),
                  requested=access, not_requested=~access)
    for key, idx in groups.items():
        rows[key] = dict(both=int((idx & a & b).sum()),
                         left_only=int((idx & a & ~b).sum()),
                         right_only=int((idx & ~a & b).sum()),
                         neither=int((idx & ~a & ~b).sum()))
    return rows


def evaluate(job, labels, work, out, roman=None, check_upstream=False, details=None):
    runs, frames = load_runs(job, raw=True, received=True)
    pairs = pairs_of(runs)
    rankings = release_ranks(job, frames, pairs)
    source = json.loads((work/'predictions.json').read_bytes())
    timing_path = work/'timing.json'
    timing = json.loads(timing_path.read_bytes()) if timing_path.exists() else None
    if source['inputs'] != hashes(job) or (timing and source['inputs'] != timing['inputs']):
        raise ValueError('Different evidence or library')
    files = {f: work/(f+'.npz') for f in FAMILIES}
    if {n: file_hash(f) for n, f in files.items()} != source['outputs']:
        raise ValueError('Changed CrossMaps matrices')
    if roman:
        files.update(roman_near=roman/'near.npz', roman_wide=roman/'all.npz')
    sealed = {n: file_hash(f) for n, f in files.items()}
    if roman:
        manifest = json.loads((roman/'manifest.json').read_bytes())
        if (manifest['blind_sha256'] != file_hash(job/'received/blind.json')
                or any(sealed['roman_'+window] != manifest['windows'][window]['all']['sha256']
                       for window in ('near', 'wide'))):
            raise ValueError('Different ROMAN replay')
    mats = ablations({k: load_mat(path, pairs) for k, path in files.items()})
    baseline = json.loads((job/'received/raw.json').read_bytes())
    if not baseline['raw'] or baseline['order'] != file_hash(job/'received/blind.json'):
        raise ValueError('Wrong source for canonical request audit')
    audits = dict(crossmaps=audit_rows(
        pairs, mats, baseline['predictions'], {name: name for name in FAMILIES}))
    if roman:
        for win, path in [('near', 'near-rows.json'), ('wide', 'rows.json')]:
            if manifest['windows'][win]['responses'] != file_hash(roman/path):
                raise ValueError('Changed ROMAN requests')
            key = 'roman_'+win
            audits[key] = audit_rows(pairs, mats, json.loads((roman/path).read_bytes()),
                                     {key: 'roman'})
        # Added after examining the controlled matcher scores. Only fill
        # abstentions; never overrule a cascade proposal using its GT error.
        mats['posthoc'] = fallback(mats['cascade'], mats['roman_wide'])
    ev = cohort(labels, runs, frames, pairs)
    access = rankings[0][ev.ids] <= 2
    yaws = np.array([grade(ev.truth[z], None)['yaw'] for z in ev.ids])
    arms, statuses = {}, {}
    for name, mat in mats.items():
        score, outcomes = arm_stats(ev, mat, access, check_upstream)
        arms[name], statuses[name] = score, outcomes
        print(name, score['outcome'], score['heading']['macro'],
              score['place']['auc'], score['top'], flush=True)
    previous = json.loads((job/'received/score.json').read_bytes())
    for name in FAMILIES:
        old = previous['raw']['given'][name]
        observed = arms[name]['outcome']
        if (old['correct'] != observed.get('ok', 0) or
                old['n'] != len(ev.ids)-observed.get('miss', 0)):
            raise ValueError('Different E25 supplied-pairs result: '+name)
    if (len(ev.ids) != previous['raw']['eligible'] or access.sum() != previous['raw']['accessible']
            or len(ev.cross[0]) != previous['total']-previous['missing']
            or previous['references'] != {n: file_hash(labels/(n+'.csv')) for n in ORDER}
            or previous['requests'] != file_hash(job/'received/blind.json')):
        raise ValueError('Different E25 labels, schedule or request set')
    contrasts = [('strong', 'texture'), ('texture', 'layout'), ('texture', 'cascade')]
    if roman:
        contrasts.extend([('cascade', 'roman_wide'), ('cascade', 'roman_near'),
                          ('local', 'roman_near'), ('graph', 'roman_wide'),
                          ('cascade', 'posthoc')])
    comparisons = {a+'_vs_'+b: complement(statuses[a], statuses[b], yaws, access)
                   for a, b in contrasts}
    if sealed != {n: file_hash(f) for n, f in files.items()}:
        raise ValueError('Fit files changed')
    if details:
        with details.open('x') as stream:
            table = csv.writer(stream)
            table.writerow(['target', 'source', 'yaw', 'best_query_rank', *statuses])
            for i, z in enumerate(ev.ids):
                table.writerow([*pairs[z], yaws[i], rankings[0][z],
                                *[r[i] for r in statuses.values()]])
    write(out, dict(predictions=source, timing=timing, matrices=sealed,
                    score_reference=file_hash(job/'received/score.json'),
                    pairs=len(pairs), known=len(ev.cross[0]), eligible=len(ev.ids),
                    accessible=int(access.sum()), upstream=check_upstream,
                    arms=arms, comparisons=comparisons, landmarks=landmarks(job, ev, yaws),
                    retrieval=reach(ev, rankings, statuses, yaws), audited_rows=audits))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('job', 'labels', 'work', 'out'):
        cli.add_argument(name, type=Path)
    cli.add_argument('--roman', type=Path)
    cli.add_argument('--details', type=Path)
    cli.add_argument('--check-upstream', action='store_true')
    evaluate(**vars(cli.parse_args()))

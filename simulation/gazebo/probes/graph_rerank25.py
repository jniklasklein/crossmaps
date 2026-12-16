"""E25: redo global request scheduling on packet receipt, not sensor stamps.

Recompute the search from scratch. Reuse an RGB-D outcome only for an
identical *directed* request, i.e. the exact same two input captures, with
no scene or promotion decision reused. No change to sensor-time results.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from time import monotonic

import numpy as np

from full_data import file_hash, write
from graph_search25 import search, rgbd_inputs
from paired_prepare import ORDER


def events_for_drive(name, index, clock):
    stamps, elapsed = clock['t_ns'], clock['elapsed_ns']
    if (index['name'] != name or not np.array_equal(index['stamps'], stamps)
            or elapsed.shape != stamps.shape or stamps.ndim != 1
            or elapsed.dtype.kind != 'i' or stamps.dtype.kind != 'i'
            or np.any(np.diff(stamps) <= 0) or np.any(np.diff(elapsed) <= 0)
            or np.any(elapsed < 0)):
        raise ValueError(f'Inconsistent receipt clock: {name}')
    events = []
    for c in index['centres']:
        i = c['index']
        if not 0 <= i < len(stamps) or c['t'] != stamps[i]:
            raise ValueError('Different centre exposure')
        events.append((int(elapsed[i]), name, c['key']))
    return events


def prefixes(events, vectors, result, names=ORDER):
    """Remove future descriptors and check the whole surviving request prefix."""
    events = sorted(events)
    stamps = {k: t for t, _, k in events}
    for r in result['requests']:
        q, k = r['keys']
        if stamps[q] != r['elapsed_ns'] or stamps[k] > stamps[q]:
            raise ValueError('Unreleased target')
    checks = []
    for fraction in (.25, .50, .75):
        cutoff = events[int(fraction*len(events))][0]
        prefix = [e for e in events if e[0] <= cutoff]
        observed = search(prefix, {key: vectors[key] for _, _, key in prefix}, names)
        expected = [r for r in result['requests'] if r['elapsed_ns'] <= cutoff]
        if observed['requests'] != expected:
            raise ValueError('Receipt prefix mismatch')
        checks.append(dict(elapsed_ns=cutoff, centres=len(prefix), requests=len(expected)))
    return checks


def rerank(job, old):
    clock_hashes, events, original = {}, [], []
    for name in ORDER:
        index = job/'data'/name/'index.json'
        if file_hash(index) != old['sources'][name]:
            raise ValueError('Changed source index')
        data = json.loads(index.read_bytes())
        path = job/'receipt'/(name+'.npz')
        clock_hashes[name] = file_hash(path)
        with np.load(path, allow_pickle=False) as clock:
            events.extend(events_for_drive(name, data, clock))
        original.extend((c['elapsed_ns'], name, c['key']) for c in data['centres'])
    path = job/'results'/'dino.npz'
    if file_hash(path) != old['dino_sha256']:
        raise ValueError('Changed DINO archive')
    with np.load(path, allow_pickle=False) as dino:
        vectors = dict(dino)
    if set(vectors) != {k for _,_,k in events}:
        raise ValueError('Incomplete DINO archive')
    sensor = search(original, vectors)
    if any(old[key] != sensor[key] for key in ('links','requests','sizes','verified_status')):
        raise ValueError('Invalid original requests')
    result = search(events, vectors)
    result.update({k: old[k] for k in ('sources','dino_sha256','model','weights_sha256')})
    result.update(centres=len(events), clocks=clock_hashes,
                  prefixes=prefixes(events, vectors, result))
    return result


def validated_outcomes(old, verified, blind_hash, settings):
    """No missing result can silently count as a rejected pair."""
    if (verified['verified_status'] != 'all' or verified['blind_sha256'] != blind_hash
            or verified['verifier'] != settings or verified['checks'] != len(old['requests'])
            or sum(verified['reasons'].values()) != verified['checks']
            or any(old[key] != verified[key] for key in ('sources','requests','dino_sha256'))
            or len(old['links']) != len(verified['links'])):
        raise ValueError('Incomplete or incompatible original RGB-D replay')
    outcomes = {}
    for link, prior in zip(verified['links'], old['links']):
        if dict(link, verified=[]) != prior:
            raise ValueError('Changed RGB-D orders')
        lane = {tuple(keys): None for keys in prior['order']['global']}
        for hit in link['verified']:
            pair = tuple(hit['keys'])
            T = np.asarray(hit['camera'], dtype=float)
            if (pair not in lane or lane[pair] is not None or T.shape != (4,4)
                    or not np.isfinite(T).all() or not np.allclose(T[3], [0,0,0,1])
                    or not np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-5)
                    or not np.isclose(np.linalg.det(T[:3,:3]), 1.)):
                raise ValueError('Invalid RGB-D fit')
            lane[pair] = T
        outcomes.update(lane)
    if (len(outcomes) != len(old['requests'])
            or set(outcomes) != {tuple(r['keys']) for r in old['requests']}
            or sum(v is not None for v in outcomes.values()) != verified['reasons'].get('verified', 0)):
        raise ValueError('RGB-D support incomplete')
    return outcomes


def fill(result, outcomes, verify):
    """Use ordered keys for delta checks and preserve the new request order."""
    rows = {(row['query'], row['peer']): dict(row, verified=[]) for row in result['links']}
    order = [tuple(r['keys']) for r in result['requests']]
    novel = [pair for pair in order if pair not in outcomes]
    extra = dict(zip(novel, verify(novel)))
    if len(set(order)) != len(order) or len(extra) != len(novel):
        raise ValueError('Missing or duplicated delta check')
    counts = Counter()
    for r, pair in zip(result['requests'], order):
        T = outcomes[pair] if pair in outcomes else extra[pair]
        if T is not None:
            rows[r['query'], r['peer']]['verified'].append(dict(keys=r['keys'], camera=T))
            counts['verified'] += 1
        else:
            counts['rejected'] += 1
    return dict(result, links=list(rows.values()), verified_status='all', checks=len(order),
                new_checks=len(novel), reused_checks=len(order)-len(novel),
                dropped_checks=len(set(outcomes)-set(order)), reasons=counts)


def run(job, workers, search_only):
    from annex_score import geometry, VERIFY, worker_settings
    src = job/'results'
    dest = job/'received'
    original = src/'blind.json'
    old = json.loads(original.read_bytes())
    result = rerank(job, old)
    dest.mkdir(exist_ok=True)
    blind = dest/'blind.json'
    if not blind.exists():
        write(blind, result)
    elif json.loads(blind.read_bytes()) != result:
        raise ValueError('Different receipt replay already exists')
    print(len(result['requests']), 'receipt requests;', result['prefixes'], flush=True)
    if search_only:
        return
    original_fits = src/'rgbd.json'
    outcomes = validated_outcomes(old, json.loads(original_fits.read_bytes()), file_hash(original), VERIFY)

    def verify(novel):
        print(len(novel), 'new directed checks', flush=True)
        if not novel:
            return []
        frames, _ = rgbd_inputs(job, old['sources'])

        def fit(pair):
            a, b = pair
            checked = geometry.verify_rgbd(frames[a], frames[b], **VERIFY)
            return checked['T_target_source'] if checked['ok'] else None

        with worker_settings(len(frames)), ThreadPoolExecutor(workers) as pool:
            return list(pool.map(fit, novel))

    start = monotonic()
    report = fill(result, outcomes, verify)
    report.update(verifier=VERIFY, blind_sha256=file_hash(blind),
                  original_rgbd_sha256=file_hash(original_fits), delta_s=monotonic()-start)
    write(dest/'rgbd.json', report)
    print(report['reasons'], flush=True)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job', type=Path)
    cli.add_argument('--search-only', action='store_true')
    cli.add_argument('--workers', type=int, default=7)
    run(**vars(cli.parse_args()))

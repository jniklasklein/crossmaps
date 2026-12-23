"""Nov 29 isolated two-check opportunities after inspecting pair-level results.

This is a new endpoint on a previously examined drive, not a held-out scene
or observed failure rate. A promotion survives if both original checks pass
the causal guard at their own query times. No witness is re-ranked or retried.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2

from alignment_pairs import APP, SCORING, read, sha
from collab_backend import plain
from maze_context import PILOT, THIRD
from maze_context_history import evaluate, fingerprints, promoted, summarize


def hashes():
    paths = [PILOT/(THIRD+'.json')]
    paths += [Path(__file__).with_name(k+'.py') for k in (
        'maze_context_history','annex_score','export_retained_maze')]
    paths += [APP/('collab_'+k+'.py') for k in ('evaluation','scene_context','context_history')]
    return dict(fingerprints(),**{p.name:sha(p) for p in paths})


def audit(pair_dir, majority, out):
    if out.exists():
        raise FileExistsError(out)
    before = hashes()
    report_sha = sha(majority)
    script_sha = sha(Path(__file__))
    from collab_context_history import MajorityHistory

    # Same native benchmark_alignment_aliases.episodes cold starts as Nov 30.
    # Enumerate without labels or the guard; then recompute all causal decisions
    # on a separate load of the frozen keyframes before joining the judge.
    ledger = promoted(THIRD,pair_dir)
    trial = evaluate(THIRD,pair_dir,{},MajorityHistory)
    trial.pop('context_ms_p50_p95')
    saved = read(majority)
    previous, = [r for r in saved['runs'] if r['name']==THIRD]
    if (saved['rule']!='majority' or saved['scoring']!=SCORING
            or any(saved['hashes'].get(k)!=v for k,v in before.items())
            or plain(trial)!={k:v for k,v in previous.items() if k!='context_ms_p50_p95'}):
        raise ValueError('Frozen guard, inputs, labels or pair decisions differ')

    active = [tuple(map(tuple,case)) for case in ledger['promoted']]
    rows = {tuple(d['pair']):d['evidence'] for d in trial['diagnostics']}
    correct = {tuple(d['pair']) for d in trial['diagnostics'] if d['correct']}
    stats = summarize(rows,correct,active)
    if len(set(map(frozenset,active)))!=len(active):
        raise ValueError('Duplicate isolated episode')
    if before!=hashes() or report_sha!=sha(majority) or script_sha!=sha(Path(__file__)):
        raise ValueError('Source or frozen majority receipt changed during replay')
    by_arm = dict(raw=stats['raw'],pair=stats['pair'],majority=stats['history'])
    examples = [dict(indexes=case,correct=[p in correct for p in case],
                     pair_kept=not any(rows[p]['pair_veto'] for p in case),
                     majority_kept=not any(rows[p]['veto'] for p in case))
                for case in active if not correct.issuperset(case)]
    result = dict(name=THIRD,scope=__doc__,hashes=dict(before,script=script_sha,majority=report_sha),
                  ledger_sha=hashlib.sha256(json.dumps(ledger,sort_keys=True).encode()).hexdigest(),
                  scoring=SCORING,receipt=trial['receipt'],actual_grid_sha=trial['actual_grid_sha'],
                  measurements_sha=ledger['measurements'],cohort=trial['cohort'],
                  isolated_cases=ledger['cases'],arms=by_arm,indexes=saved['indexes'],
                  aliases=examples)
    with out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
    print({name:s['promotions'] for name,s in by_arm.items()})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pair_dir',type=Path)
    parser.add_argument('majority',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    audit(**vars(parser.parse_args()))

"""Post hoc observability control. Replay only on previously frozen evidence.

Reconstruct the native Nov 29 ledger and check its digest. Both Nov 30
ledgers are already available. No re-ranking, retries or future frames.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2

from maze_context_history import LEDGER_SHA, promoted, read, sha, summarize, THIRD
from collab_context_admission import status


def compare(rows, truth, active):
    decisions = {p:status(e) for p,e in rows.items()}
    def score(allowed):
        flags = {p:dict(veto=not allowed(p,e), pair_veto=False, abstain=False)
                 for p,e in rows.items()}
        return summarize(flags,truth,active)['history']

    return dict(native=score(lambda p,e:True),
                count_only=score(lambda p,e:e['pair_tested']>=3),
                history=score(lambda p,e:not e['veto']),
                history_and_count=score(lambda p,e:not e['veto'] and e['pair_tested']>=3),
                conditional=score(lambda p,e:decisions[p]=='eligible'),
                pending=[p for p,d in decisions.items() if d=='wait'])


def run(pair_dir, folder, out):
    if out.exists():
        raise FileExistsError(out)
    ledger = folder/'maze-context-promotions.json'
    third = folder/'maze-third-episodes.json'
    majority = folder/'mh-majority.json'
    reference = read(third)
    if sha(ledger)!=LEDGER_SHA or sha(majority)!=reference['hashes']['majority']:
        raise ValueError('Different source decision records')
    ledgers = read(ledger)['drives']
    entry = promoted(THIRD,pair_dir)
    if hashlib.sha256(json.dumps(entry,sort_keys=True).encode()).hexdigest()!=reference['ledger_sha']:
        raise ValueError('Different Nov 29 ledger')
    ledgers[THIRD] = entry
    report = {}
    for trial in read(majority)['runs']:
        name = trial['name']
        episodes = ledgers[name]
        if episodes['measurements']!=trial['measurements_sha']:
            raise ValueError('Incorrect measurement source')
        active = [tuple(map(tuple,x)) for x in episodes['promoted']]
        rows = {tuple(d['pair']):d['evidence'] for d in trial['diagnostics']}
        truth = {tuple(d['pair']) for d in trial['diagnostics'] if d['correct']}
        results = compare(rows,truth,active)
        baseline = reference['arms']['majority'] if name==THIRD else trial['arms']['history']
        if results['history']!=baseline:
            raise ValueError('Different baseline')
        report[name] = results
        print(name,results['conditional'],flush=True)
    with out.open('x') as stream:
        json.dump(dict(scope=__doc__,hashes={p.name:sha(p) for p in (third,ledger,majority)},
                       runs=report),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('pair_dir','folder','out'):
        parser.add_argument(key,type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))

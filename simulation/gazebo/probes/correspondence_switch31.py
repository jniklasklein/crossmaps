"""What changed behind the indoor hit count? E31 post-hoc paired-slot audit.

A query can buy only slot 2 (if slot 1 exceeds the lane's remaining
credit). Never infer a slot-1 result from the mere presence of a check.
A late layout substitution has to use two already-purchased alternatives;
all different requests therefore involve exactly the final paid slot.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

import correspondence_score31 as score
from scene_replay27 import digest


def outcomes(pred, truth):
    checks = {}
    for f in pred['fits']:
        q, t = f['q'], f['t']
        delta = score.error(f['T'], np.linalg.inv(truth[t]) @ truth[q])
        checks[q,t] = ('withheld' if f['context']['veto']
                       else score.prior.outcome(delta, .10))
    return [(q, peer, [(t, checks.get((q,t),'miss')) for t in selected])
            for q, peer, selected in pred['queries']]


def compare(before, after):
    transitions = Counter()
    for (q,a,left), (r,b,right) in zip(before, after, strict=True):
        if q != r or a != b or len(left) != len(right) or left[:-1] != right[:-1]:
            raise ValueError('Different lane, order or first observation')
        if left == right:
            continue
        if not 1 <= len(left) <= 2 or left[-1][0] == right[-1][0]:
            raise ValueError('Only the last paid camera could be substituted')
        prefix = left[0][1] if len(left) == 2 else 'unpaid'
        transitions[prefix, left[-1][1], right[-1][1]] += 1
    return transitions


def summarize(transitions):
    counts = dict(changed=sum(transitions.values()), gained=0, lost=0,
                  gained_with_correct_first=0, lost_with_correct_first=0)
    pairs = Counter()
    for (prefix, a, b), n in transitions.items():
        pairs[a+' -> '+b] += n
        if (a == 'correct') != (b == 'correct'):
            key = 'gained' if b == 'correct' else 'lost'
            counts[key] += n
            if prefix == 'correct':
                counts[key+'_with_correct_first'] += n
    return dict(counts, second_slot=dict(pairs),
                by_first=[dict(first=p,before=a,after=b,n=n)
                          for (p,a,b),n in sorted(transitions.items())])


def evaluate(args):
    score.old.check()
    code = score.replay.sources()
    report = json.loads((args.out/'scores.json').read_bytes())
    if report['code'] != code:
        raise ValueError('Wrong prediction source')
    trials = {name:score.sealed(args,name,code) for name in score.old.SCENES}
    if any(trial[-1] != report['results'][name]['seal'] for name,trial in trials.items()):
        raise ValueError('Different predictions from camera evaluation')
    totals = {'G-J':Counter(), 'S-K':Counter()}
    scenes = {}
    for name,(frames,_,_,preds,_,h) in trials.items():
        gt = score.old.reference(name)
        truth = {f['id']:gt[f['robot_id']][f['index']] for f in frames}
        scenes[name] = dict(seal=h)
        for key in totals:
            a,b = key.split('-')
            transitions = compare(outcomes(preds[a],truth), outcomes(preds[b],truth))
            row = summarize(transitions)
            changes = report['results'][name]['changes'][key]
            if (row['changed'] != changes['different'] or
                    any(row[k]-row[k+'_with_correct_first'] != changes[k]
                        for k in ('gained','lost'))):
                raise ValueError('Mismatch with camera evaluation')
            scenes[name][key] = row
            totals[key].update(transitions)
    return dict(source=digest(Path(__file__)),camera_scores=digest(args.out/'scores.json'),
                indoor={k:summarize(v) for k,v in totals.items()}, scenes=scenes)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage', choices=['score','check'])
    score.replay.arguments(cli)
    args = cli.parse_args()
    result = evaluate(args)
    path = args.out/'switches.json'
    if args.stage == 'check':
        if result != json.loads(path.read_bytes()):
            raise ValueError('Different slot transitions')
    else:
        with path.open('x') as out:
            json.dump(result,out,sort_keys=True,allow_nan=False,indent=2)
            out.write('\n')
    print(result['indoor'])

"""Recount E11 full/cold decisions. Scores are occurrences, not iid trials."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path


def summarize(rows, regime, phase):
    picks = defaultdict(Counter)
    fits = Counter()
    count = Counter()
    withdrawals = 0
    for scene in rows:
        stage = scene['results'][regime]
        arm = stage[phase]
        count.update(cases=1,checks=stage['checks'],verified=stage['verified'],
                     blocked=arm['blocked'],coherent=arm['coherent'])
        for name,links in arm['picks'].items():
            if len({tuple(p['link']) for p in links})!=len(links):
                raise ValueError('Repeated decision for a single link')
            if any(p['outcome'] not in ('correct','unscored','wrong') for p in links):
                raise ValueError('Missing verdict')
            picks[name].update(p['outcome'] for p in links)
        if regime=='full':
            fits.update(scene['fits'])
            withdrawals += scene['audit']['withdrawn']
            if sum(scene['fits'].values())!=stage['verified']:
                raise ValueError('Missing or spurious grades')
    d = dict(count, picks={k:[v['correct'],v['wrong'],v['unscored']] for k,v in picks.items()})
    if regime=='full':
        d.update(fits=fits,withdrawn=withdrawals if phase=='revised' else 0)
    return d


def collect(folder):
    groups = defaultdict(list)
    policy = screen = None
    for name in ('e10','terminal','held','survey','twins','trios','twin_trios'):
        data = json.loads((folder/(name+'.json')).read_bytes())
        if policy is not None and policy!=data['code']:
            raise ValueError('Different frozen matcher')
        policy = data['code']
        if name=='trios':
            screen = data['screen']
            if len(data['cases'])!=screen['eligible']:
                raise ValueError('Missing eligible trios')
        for k,r in data['cases'].items():
            if name=='e10':
                group = 'aria' if k.startswith('room') else 'roman'
            elif name in ('twins','twin_trios'):
                group = name+'_'+k.split('_')[-1]
            elif name=='trios':
                group = 'terminal_trios'
            else:
                group = 'isolated_pairs'
            groups[group].append(r)
    results = {mode:{stage:{k:summarize(rows,mode,stage) for k,rows in groups.items()}
                     for stage in ('original','revised')} for mode in ('full','cold')}
    sensitivity = {}
    for room,stress in json.loads((folder/'sensitivity.json').read_bytes()).items():
        lost = [case['removed'] for case in stress['cases'] if not case['remaining']]
        trials = stress['permutations']
        sensitivity[room] = dict(lost=lost, exposures=len(stress['cases'])+stress['unchanged'],
                                 seeds=len(trials), **{arm:sum(bool(t[arm]['picks']) for t in trials)
                                                       for arm in ('geometry','guards','layout')})
    return dict(order=['correct','wrong','unscored'],screen=screen,results=results,sensitivity=sensitivity)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--save',action='store_true')
    args = parser.parse_args()
    summary = collect(args.folder)
    target = args.folder/'summary.json'
    if args.save:
        with target.open('x') as out:
            json.dump(summary,out,sort_keys=True,allow_nan=False,separators=(',',':'))
            out.write('\n')
    elif json.loads(target.read_bytes())!=summary:
        raise ValueError('Summary changed')
    print('full revised · correct / wrong / unscored')
    for key,v in summary['results']['full']['revised'].items():
        print(key, v['cases'],v['checks'],v['fits'],
              {k:v['picks'][k] for k in ('raw','direct','geometry','guards','robust')})
    print(summary['screen'],summary['sensitivity'])

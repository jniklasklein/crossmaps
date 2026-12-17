"""Join reference poses to sealed E27 predictions; no proposals or tuning here."""
import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np

from collab_evaluation import error
from scene_replay27 import digest, dump, sources, pipe


def outcome(delta, limit):
    return 'correct' if delta[0] <= limit and delta[1] <= 5. else 'wrong'


def tally(values):
    counts = Counter(values)
    return {k:counts[k] for k in ('correct','wrong','unknown')}


def joint(a, b):
    # A measured contradiction is enough to disprove a joint hypothesis.
    if 'wrong' in (a,b):
        return 'wrong'
    return 'correct' if a == b == 'correct' else 'unknown'


def trajectory(poses, reference):
    """Camera-centre translation, one SE(3) gauge for the connected team."""
    keys = sorted(set(poses).intersection(reference))
    if len(keys) < 3:
        return None
    x,y = [np.array([np.asarray(row[k])[:3,3] for k in keys]) for row in (poses, reference)]
    x -= x.mean(0)
    y -= y.mean(0)
    u,_,v = np.linalg.svd(x.T @ y)
    u[:,2] *= np.linalg.det(u @ v)
    return dict(n=len(keys),rmse_m=float(np.sqrt(np.mean(np.sum((x @ u @ v-y)**2,axis=1)))))


def summary(pred, frames, classify, gt):
    raw = {(x['q'],x['t']):classify(x['q'],x['t'],x['T']) for x in pred['fits']}
    rejected = [raw[x['q'],x['t']] for x in pred['fits'] if (x['context'] or {}).get('veto')]
    def query(q,t):
        return q, frames[t]['robot_id']
    kept = {(q,t):raw[q,t] for q,t,T in pred['rows']}
    hits = {query(q,t) for (q,t),grade in kept.items() if grade=='correct'}
    first, first_good = {}, {}
    decisions, factors = [], {}
    for e in pred['proofs']:
        earlier, now = [pred['rows'][e[k]][:2] for k in ('earlier','now')]
        q,t = now
        for a,b in (earlier, now):
            factors.setdefault(frozenset((a,b)),kept[a,b])
        status = joint(kept[tuple(earlier)],kept[q,t])
        a,b = frames[q]['robot_id'],frames[t]['robot_id']
        first.setdefault((a,b),status)
        if status == 'correct':
            first_good.setdefault(':'.join(sorted((a,b))),round(frames[q]['arrival_s'],3))
        decisions.append(status)
    connected = len(pred['components']) == 1
    return dict(bytes=pred['bytes'], wire=pred['wire'], checks=sum(len(row[-1]) for row in pred['queries']),
                empty=sum(not v for _,_,v in pred['queries']), before=tally(raw.values()),
                context_tested=sum((x['context'] or {}).get('tested',0)>0 for x in pred['fits']),
                veto=tally(rejected), kept=tally(kept.values()), hits=len(hits),
                proofs=tally(decisions), first=tally(first.values()),factors=tally(factors.values()),
                first_correct_s=first_good, good_links=len(first_good),
                largest_component=max(map(len,pred['components'])),
                trajectory=trajectory(pred['poses'],gt) if connected and gt else None),hits


def read_predictions(path):
    seal = json.loads((path/'seal.json').read_bytes())
    if seal['code'] != sources() or set(seal['hashes']) != set(pipe.ARMS):
        raise ValueError('Different code or incomplete trial')
    preds = {}
    for k,h in seal['hashes'].items():
        file = path/(k+'.json')
        if digest(file) != h:
            raise ValueError('Modified predictions')
        preds[k] = json.loads(file.read_bytes())
    return seal,preds


def score(path, bank):
    seal,preds = read_predictions(path)
    name = seal['name']
    if name == 'outdoor':
        import scene_outdoor27 as adapter
    else:
        import scene_maze27 as adapter
    if digest(Path(adapter.__file__)) != seal['adapter']:
        raise ValueError('Adapter changed')
    frames,grid,receipt = adapter.load(name, bank)
    if json.loads(json.dumps(receipt)) != seal['inputs']:
        raise ValueError('Different input or cached measurement')
    data = {f['id']:f for f in frames}
    gt = adapter.reference(name,frames,receipt)
    limit = 1. if name=='outdoor' else .10
    if gt is None:
        bounds = adapter.negative_bounds(name,frames,receipt)
        def classify(q,t,T):
            return adapter.classify(bounds,q,t,T)
    else:
        def classify(q,t,T):
            if q not in gt or t not in gt:
                return 'unknown'
            return outcome(error(T,np.linalg.inv(gt[t]) @ gt[q]),limit)
    eligible = None
    if gt and name != 'outdoor':
        eligible = {q for (q,t),v in grid.items() if v['ok'] and
                    classify(q,t,v['T_target_source']) == 'correct'}
    arms, changes = {}, {}
    hits = None
    for arm,pred in sorted(preds.items()):
        row, positive = summary(pred,data,classify,gt)
        if eligible is not None and not {q for q,t in positive}.issubset(eligible):
            raise ValueError('Improper eligible query')
        if hits is not None:
            changes[arm] = dict(gained=len(positive-hits),lost=len(hits-positive))
        arms[arm],hits = row,positive
    return dict(observations=seal['observations'],audit=seal['audit'],input_digest=digest(path/'seal.json'),
                adapter=seal['adapter'],predictions=seal['hashes'],reference_frames=len(gt or {}),
                opportunities=len(eligible) if eligible is not None else None,limit_m=limit,arms=arms,
                changes=changes)


def totals(runs):
    def summed(key):
        return {k:sum(r[k] for r in key) for k in key[0]}
    result = dict(arms={},changes={},observations=summed([r['observations'] for r in runs]))
    if all(r['opportunities'] is not None for r in runs):
        result['opportunities'] = sum(r['opportunities'] for r in runs)
    for k in pipe.ARMS:
        rows = [r['arms'][k] for r in runs]
        tr = [x['trajectory'] for x in rows]
        row = {key:sum(x[key] for x in rows) for key in
               ('hits','empty','checks','bytes','good_links','context_tested')}
        row.update({field:summed([x[field] for x in rows]) for field in
                    ('before','veto','kept','proofs','first','factors')})
        row['runs_with_correct_link'] = sum(len(x['first_correct_s'])>0 for x in rows)
        row['rmse_m'] = (float(np.sqrt(sum(x['rmse_m']**2*x['n'] for x in tr) /
                                 sum(x['n'] for x in tr))) if all(tr) else None)
        row['wire'] = dict(sum((Counter(x['wire']) for x in rows),Counter()))
        result['arms'][k] = row
        if k != 'A':
            result['changes'][k] = summed([r['changes'][k] for r in runs])
    return result


def main():
    import scene_maze27
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    cli.add_argument('bank',type=Path)
    cli.add_argument('outdoor',type=Path)
    group = cli.add_mutually_exclusive_group(required=True)
    group.add_argument('--out',type=Path)
    group.add_argument('--check',type=Path)
    args = cli.parse_args()
    runs = {}
    groups = dict(maze=list(scene_maze27.MAZE),
                  static=[n for n in scene_maze27.CLIPS if n.endswith('_hold')],
                  moving=[n for n in scene_maze27.CLIPS if n.endswith('_moving')],
                  transfer=['outdoor'])
    for n in scene_maze27.names()+['outdoor']:
        read_predictions(args.folder/n)
    for n in scene_maze27.names()+['outdoor']:
        runs[n] = score(args.folder/n,args.outdoor if n=='outdoor' else args.bank)
        print(n, [r['hits'] for r in runs[n]['arms'].values()],flush=True)
    report = dict(code=sources(),runs=runs,
                  cohorts={k:totals([runs[n] for n in subset]) for k,subset in groups.items()})
    if args.check:
        if report != json.loads(args.check.read_bytes()):
            raise ValueError('Different scores')
    else:
        dump(args.out,report)


if __name__ == '__main__':
    main()

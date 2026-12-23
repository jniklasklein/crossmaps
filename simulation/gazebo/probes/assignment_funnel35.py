"""H48 · retrospective query–peer funnel on sealed E34 N/B decisions.

No new proposals, purchases or alignments. Reconstruct the cache and paid
prefix before joining references. An untried native pair remains unknown.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from copy import copy
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import struct

import cv2
import numpy as np

from collab_evaluation import error
import assignment_replay34 as replay
import assignment_score34 as score
import landmark_replay30 as old
import landmark_score30 as judge
from scene_replay27 import digest


BASE = Path(__file__).parents[1]/'baselines/object-guided-assignment-20261217/scores.json'
ROOT = 'b2fb18cdeac799e356299f3f6695445570326be6b0c2ef2ddead442b3d6ff4e8'


def affordable(wallet, key, lengths):
    """Could this camera alone be reserved at query start? No mutation."""
    trial = copy(wallet)
    trial.stats,trial.seen,trial.payload = Counter(),wallet.seen.copy(),wallet.payload.copy()
    return trial.buy(key,lengths)


def trace_query(images, wallet, history, data, lengths, fits, request, baseline):
    q,peer,paid = request
    available = set(images)
    geometry = {k for k in images if (k,'geometry') in wallet.seen}
    complete = {k for k in images if (k,'context') in wallet.seen}
    reserve = {k for k in images if affordable(wallet,k,lengths[k])}
    picks = old.cache.select(images,wallet)
    pose = data[q]['T_local_camera']
    reason,choices = 'no_second',set()
    matched,control = [],[]
    for slot,original in enumerate(picks):
        target = original
        if slot:
            # Slot one, if paid and accepted, is already in the placement
            # history. It is never a competitor for the second slot.
            shortlist = [k for k in images[1:] if k in complete][:12]
            if original not in complete:
                reason = 'runner_incomplete'
            elif len(shortlist) < 2:
                reason = 'too_few_cached'
            elif history.predict(pose) is None:
                reason = 'no_placement'
            else:
                reason,choices = 'ranked',set(shortlist)
                if not paid or paid[-1] not in choices or original != shortlist[0]:
                    raise ValueError('Unpaid or unavailable layout selection')
                target = paid[-1]
        if not wallet.buy(target,lengths[target]):
            continue
        matched.append(target)
        control.append(original)
        fit = fits.get((q,target))
        if fit is not None:
            wallet.context(target,lengths[target])
            history.add(q,target,pose,data[target]['T_local_camera'],fit)
    if matched != paid or baseline != [q,peer,control] or wallet.remaining < 0:
        raise ValueError('Different paid prefix or cache shadow')
    reachable = choices | set(paid)
    if not reachable <= reserve <= available or not complete <= geometry:
        raise ValueError('Invalid cache or affordability')
    return dict(q=q,peer=peer,available=available,affordable=reserve,geometry=geometry,
                complete=complete,ranked=choices,reachable=reachable,paid=set(paid),
                anchor=set(images[:1]),runner=set(picks[1:]),reason=reason)


def trace(frames, lengths, pred, baseline):
    """Replay only the receiver's directory, wallet and prior in release order."""
    data = {f['id']:f for f in frames}
    robots = {f['robot_id'] for f in frames}
    wallets = {(x,y):old.replay.protocol.Wallet(True) for x in robots for y in robots if x!=y}
    histories = {lane:old.layout.Placement() for lane in wallets}
    indices = defaultdict(old._GlobalIndex)
    fits = {(f['q'],f['t']):f for f in pred['fits']}
    log = iter(zip(pred['queries'],baseline,strict=True))
    rows = []
    for _,batch in groupby(frames,key=lambda f:f['arrival_s']):
        batch = list(batch)
        for f in batch:
            q,x = f['id'],f['robot_id']
            indices[x].add(f)
            size = len(indices[x].encode(q)) + len(struct.pack('<II',*lengths[q]))
            for y in robots-{x}:
                wallets[y,x].advertise(q,size)
        for f in batch:
            q,x = f['id'],f['robot_id']
            for y in sorted(indices.keys()-{x}):
                request,base = next(log)
                images = [k for k,_ in indices[x].rank(q,indices[y],'global')]
                if request[:2] != [q,y] or set(images) != indices[y].features.keys():
                    raise ValueError('Unrankable or out-of-order release')
                rows.append(trace_query(images,wallets[x,y],histories[x,y],data,lengths,
                                        fits,request,base))
    stats = dict(placed=sum(bool(r['ranked']) for r in rows),
                 eligible=sum(r['reason'] in ('ranked','no_placement') for r in rows),
                 swaps=sum(r['paid'] != set(b[2]) for r,b in zip(rows,baseline,strict=True)))
    wire = sum((w.payload for w in wallets.values()),Counter())
    if (next(log,None) is not None or dict(wire)!=pred['wire'] or
            any(pred['stats'].get(k,0)!=v for k,v in stats.items())):
        raise ValueError('Different E34 search or budget')
    return rows


def measurements(args,name,receipt,meta,controls,preds,registered):
    """Pool ordered native trials, never extrapolate from a reverse check."""
    read = replay.groups.read
    pooled = {**controls, **preds}
    parent = registered['seal']
    for folder,arms in ((args.out,('HG','GC')),(args.independent,'I'),(args.groups,'DF')):
        manifest = read(folder/name/'seal.json',parent)
        parent = manifest['parent']
        for arm in arms:
            pooled[arm] = read(folder/name/(arm+'.json'),manifest['hashes'][arm])
    recorded = replay.prior.measurements(pooled)
    if name in judge.SCENES:
        archive = args.indoor/name/'predictions'
        if digest(archive/'seal.json') != registered['e28']:
            raise ValueError('Unregistered E28 measurements')
        base = old.replay.native_memo(args.indoor/name,receipt)
    else:
        base = {k:v['T_target_source'].tolist() if v['ok'] else None for k,v in meta.items()}
    if name not in judge.SCENES and recorded.keys()-base.keys():
        raise ValueError('Native grid incomplete')
    for k,v in recorded.items():
        if base.setdefault(k,v) != v:
            raise ValueError('Inconsistent native measurement')
    return base


def proofs(pred, grades):
    """Attribute a correct joint proof to both constituents retrospectively."""
    rows = pred['rows']
    kept = {(q,t) for q,t,T in rows if grades[q,t]=='correct'}
    confirmed,now = set(),set()
    for event in pred['proofs']:
        first,last = (tuple(rows[event[k]][:2]) for k in ('earlier','now'))
        if first in kept and last in kept:
            confirmed.update((first,last))
            now.add(last)
    return dict(kept=kept,confirmed=confirmed,confirmed_now=now)


def overlap(query, target, transform):
    """E30 depth projector at the reference pose, not a verifier outcome."""
    threshold = old.pipe.VERIFY['min_overlap']
    return (old.layout._coverage(query,target,transform) >= threshold and
            old.layout._coverage(target,query,np.linalg.inv(transform)) >= threshold)


def loss(row, targets, good, kept, confirmed):
    """One deepest stage per query, following the *same* candidate(s)."""
    if not targets:
        return 'none_identified'
    if not targets & row['affordable']:
        return 'no_credit'
    if not targets & row['reachable']:
        if targets & row['runner'] & row['affordable']:
            return 'blocked_after_anchor'
        if not targets & row['complete']:
            return ('geometry_only' if targets & row['geometry'] & row['affordable']
                    else 'not_cached')
        return 'outside_top12' if row['ranked'] else row['reason']
    if not targets & row['paid']:
        return 'ranked_out'
    if not targets & row['paid'] & good:
        return 'no_correct_fit'
    if not targets & kept:
        return 'vetoed'
    if not targets & confirmed:
        return 'not_confirmed'
    return 'confirmed'


STAGES = ('available','affordable','geometry','complete','anchor','runner','ranked','reachable','paid')


def accumulate(out,row,grades,evidence,proxy):
    q,paid = row['q'],row['paid']
    labels = {t:grades.get((q,t),'unmeasured') for t in row['available']}
    good = {t for t,g in labels.items() if g=='correct'}
    missing = {t for t,g in labels.items() if g=='unmeasured'}
    if paid & missing:
        raise ValueError('Missing paid native trial')
    count = out['queries']
    count['total'] += 1
    count['checks'] += len(paid)
    count['anchor_paid'] += bool(paid & row['anchor'])
    count['active_search'] += bool(row['ranked'])
    out['search'][row['reason']] += 1
    for stage in STAGES:
        candidates = row[stage]
        out['pairs'][stage] += len(candidates)
        out['measured'][stage] += len(candidates-missing)
        out['nonempty'][stage] += bool(candidates)
        out['known_correct'][stage] += bool(candidates & good)
        out['unresolved'][stage] += bool(candidates & missing and not candidates & good)
    outcomes = {labels[t] for t in paid}
    out['paid_grades'].update(labels[t] for t in paid)
    best = next((g for g in ('correct','wrong','unknown','failed') if g in outcomes),'unpaid')
    out['best_paid'][best] += 1
    for arm,sets in evidence.items():
        for key,pairs in sets.items():
            out[arm][key] += any((q,t) in pairs for t in paid)
    if proxy is None:  # Negative clips have exclusion bounds, not positive labels.
        return
    for stage in STAGES:
        out['overlap'][stage] += bool(proxy & row[stage])
    out['overlap_paid_grades'].update(labels[t] for t in paid & proxy)
    count['overlap_paid_correct'] += bool(proxy & paid & good)
    count['paid_correct_without_overlap'] += bool(paid & good) and not bool(proxy & paid & good)
    kept,confirmed = ({t for t in paid if (q,t) in evidence['N'][key]}
                      for key in ('kept','confirmed'))
    for kind,targets in (('native',good),('overlap',proxy)):
        stage = loss(row,targets,good,kept,confirmed)
        out[kind+'_loss'][stage] += 1
        out[kind+'_path']['retained'] += bool(targets & kept)
        out[kind+'_path']['confirmed'] += bool(targets & confirmed)
        if targets & row['ranked'] and not targets & row['anchor'] & paid:
            out[kind+'_runner']['opportunity'] += 1
            out[kind+'_runner']['chosen'] += bool(targets & paid)


def evaluate_scene(args,name,registered):
    cv2.setNumThreads(1)
    frames,meta,receipt,parent,controls,trees,shadow,hashes,preds = replay.load(args,name,True)
    if parent != registered['parent'] or hashes != registered['controls']:
        raise ValueError('Different E34 controls')
    with ThreadPoolExecutor(max_workers=2) as pool:
        batch = [replay.groups.relabel(f,trees[f['id']],'O') for f in frames]
        lengths = {f['id']:tuple(map(len,p)) for f,p in zip(frames,pool.map(old.pipe.pack,batch))}
    rows = trace(frames,lengths,preds['N'],shadow)
    # No references or unrequested outcomes contribute to trace reconstruction.
    memo = measurements(args,name,receipt,meta,controls,preds,registered)
    if name not in judge.SCENES and {(r['q'],t) for r in rows for t in r['available']} != memo.keys():
        raise ValueError('Different grid or release times')
    if name in judge.twins.CLIPS:
        bounds = judge.twins.negative_bounds(name,frames,receipt)
        reference = {k:sha256(np.array([*p,r],dtype='<f8').tobytes()).hexdigest()
                     for k,(p,r) in bounds.items()}
        truth = None
    elif name in judge.SCENES:
        gt = judge.reference(name)
        reference = {k:sha256(np.array(v,dtype='<f8').tobytes()).hexdigest() for k,v in gt.items()}
        truth = {f['id']:gt[f['robot_id']][f['index']] for f in frames}
    else:
        truth = judge.twins.reference(name,frames,receipt)
        reference = digest(judge.twins.RUNTIME/name/'probe-keyframe-truth.json')
    if reference != registered.get('reference',registered.get('truth')):
        raise ValueError('Reference changed')
    if truth is not None:
        inv = {k:np.linalg.inv(v) for k,v in truth.items()}
        views = {f['id']:old.layout.describe(dict(f,surfaces=[])) for f in frames}

    def grade(q,t,T):
        if T is None:
            return 'failed'
        if truth is None:
            return judge.twins.classify(bounds,q,t,T)
        return score.judge.outcome(error(T,inv[t] @ truth[q]),.10)

    grades = {k:grade(*k,v) for k,v in memo.items()}
    evidence = {a:proofs(pred,grades) for a,pred in preds.items()}
    out = defaultdict(Counter)
    for r in rows:
        q = r['q']
        proxy = None if truth is None else {
            t for t in r['available'] if overlap(views[q],views[t],inv[t] @ truth[q])}
        accumulate(out,r,grades,evidence,proxy)
    for arm in preds:
        saved = registered['arms'][arm]
        if (saved['hits'] != out[arm]['kept'] or saved['checks'] != out['queries']['checks']
                or saved['queries'] != len(rows)
                or any(saved['before'][g]!=out['paid_grades'][g] for g in ('correct','wrong','unknown'))):
            raise ValueError('Different paid grades or coverage')
    if name in judge.twins.MAZE and out['known_correct']['available'] != registered['opportunities']:
        raise ValueError('Different native opportunities')
    print(name,len(rows),'queries',out['known_correct']['available'],'known correct',flush=True)
    return dict(out)


def evaluate(args):
    judge.check()
    code = digest(Path(__file__))
    base = replay.groups.read(BASE,ROOT)
    indoor = BASE.parents[1]/'object-guided-indoor-20261217/scores.json'
    e28 = json.loads(indoor.read_bytes())['results']
    if replay.sources()!=base['code'] or any(
            digest(Path(__file__).with_name(k)) != v for k,v in base['judge'].items()):
        raise ValueError('Changed E34 source or judge')
    # Verify all 18 sealed prediction inventories before reading any reference.
    for name in replay.NAMES:
        row = base['results'][name]
        seal = replay.groups.read(args.out/name/'seal.json',row['seal'])
        for folder,files in ((args.out,seal['hashes']),(args.independent,seal['controls'])):
            if any(digest(folder/name/(a+'.json'))!=v for a,v in files.items()):
                raise ValueError('Changed predictions: '+name)
        if name in judge.SCENES:
            row['e28'] = e28[name]['seal']
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {n:pool.submit(evaluate_scene,args,n,base['results'][n]) for n in replay.NAMES}
        results = {name:job.result() for name,job in jobs.items()}
    cohorts = {}
    for group,names in score.prior.GROUPS.items():
        sums = defaultdict(Counter)
        for name in names:
            for key,counts in results[name].items():
                sums[key].update(counts)
        cohorts[group] = dict(sums)
    if code != digest(Path(__file__)) or replay.sources()!=base['code']:
        raise ValueError('Changed analysis during evaluation')
    return dict(code=code,e34=ROOT,e28=digest(indoor),cohorts=cohorts,results=results)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',choices=('score','check'))
    replay.arguments(cli)
    cli.add_argument('output',type=Path)
    cli.add_argument('--workers',type=int,default=4)
    args = cli.parse_args()
    report = evaluate(args)
    path = args.output/'funnel.json'
    if args.stage=='check':
        if report != json.loads(path.read_bytes()):
            raise ValueError('Different E35 funnel')
    else:
        with path.open('x') as out:
            json.dump(report,out,sort_keys=True,allow_nan=False,indent=2)
            out.write('\n')

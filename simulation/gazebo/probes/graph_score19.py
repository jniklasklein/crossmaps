"""E19. Replay E18's actual request order and grade frozen graph proposals."""
import argparse
from collections import Counter
import json
from pathlib import Path
import cv2
import numpy as np

from benchmark_alignment import Trial
from full_data import file_hash,write
from full_fusion import CONFIG,camera_pose,first_support
from full_rescue import Bank
from full_rescue_score import agreements,verdict
from full_score import Evaluation,stats
from graph_rules19 import graph_arms,seed_arms
from graph_request19 import rerank
from paired_images import frame
from paired_prepare import ORDER
from summarize_full import audit


def camera(bank,i,T,q):
    a,b = bank.keys[i]
    p = camera_pose(bank.centres[a],bank.centres[b],T)
    return np.linalg.inv(p) if q==a else p


def check_tracks(left,right):
    """At least two unshared tracks on each side of each graph estimate."""
    return all(min(len(a-b),len(b-a))>=2 for a,b in zip(left,right))


def given_scores(bank,ev,arms,sources):
    given = {}
    ready = {ev.rows[tuple(k)] for k in ev.ids}
    for name,est in arms.items():
        rows = [ev.judge(*bank.keys[i],est.get(i)) for i in sorted(ready)]
        summary = stats(rows)
        del summary['rows']
        extra = set(est)-set(arms['e18'])
        outside = Counter()
        for i in extra:
            a,b = bank.keys[i]
            ok = ev.judge(a,b,est[i])['ok'] if a in ev.known and b in ev.known else None
            outside[verdict([ok])] += 1
        summary['added_archive'] = dict(outside)
        opp = [i for i in ready & extra if archive_good(ev,bank,i,est[i])]
        drives = lambda i: tuple(bank.centres[k]['name'] for k in bank.keys[i])
        summary['new_opposite_drive_pairs'] = len(set(map(drives,opp)))
        if name in sources:
            summary['new_opposite_track_sets'] = len({
                (drives(i),*(tuple(sorted(s)) for s in sources[name][i])) for i in opp})
        given[name] = summary
    return given


def archive_good(ev,bank,i,pose):
    row = ev.judge(*bank.keys[i],pose)
    return row['ok'] and row['yaw']>=120


def replay(bank,ev,job,arms,sources,scores):
    trial = Trial(CONFIG,'global',{})
    views = {}
    for key,c in bank.centres.items():
        f = dict(frame(job/'data',c),surfaces=[],T_local_camera=c['camera'])
        trial._cache_features(f)
        views[key] = dict(T_local_camera=c['camera'],_view_thumbnail=f['_view_thumbnail'])
    opp = {ev.rows[tuple(k)] for k in ev.ids if ev.judge(*k,None)['yaw']>=120}
    both = {key:i for i,key in enumerate(bank.keys)}
    both.update({(b,a):i for i,(a,b) in enumerate(bank.keys)})
    results = {}
    for ranking in ('global','dual'):
        results[ranking] = {}
        reference = set()
        for name,est in arms.items():
            for replace in ([False,True] if name in sources else [False]):
                total = Counter()
                drives,seen,found,guarded_drives = set(),set(),set(),set()
                for lane in bank.blind['links']:
                    qrun,peer = lane['query'],lane['peer']
                    order = list(map(tuple,lane['order'][ranking]))
                    original = set(order)
                    base = {tuple(r['keys']):np.asarray(r['camera']) for r in lane['verified']}
                    if replace:
                        rank = {}
                        for i in est:
                            if i not in scores[name] or i in arms['e18']:
                                continue
                            a,b = bank.keys[i]
                            if bank.centres[b]['name']==qrun:
                                a,b=b,a
                            if bank.centres[a]['name']==qrun and bank.centres[b]['name']==peer:
                                rank[a,b] = scores[name][i]
                        order = rerank(order,rank)
                    total['requests'] += len(order)
                    fits, labels, extra = {},{},{}
                    for key in order:
                        q,t = key
                        i = both[key]
                        if i in opp:
                            seen.add(i)
                            total['opposite_requests'] += 1
                        if key not in original:
                            total['swaps'] += 1
                        if key in base and key in original:
                            pose = base[key]
                        elif i in est:
                            pose = camera(bank,i,est[i],q)
                            if i not in arms['e18']:
                                extra[key] = i
                        else:
                            continue
                        fits[key] = pose
                        good = ev.judge(t,q,pose,camera=True)['ok'] if q in ev.known and t in ev.known else None
                        labels[key] = good
                        total[verdict([good])] += 1
                        if i in opp and good:
                            found.add(i)

                    hits = list(agreements(order,fits,views,trial))
                    first = first_support(order,fits,views,trial)
                    if bool(hits)!=bool(first) or (hits and list(map(list,hits[0]))!=first['pairs']):
                        raise ValueError('Different first agreement')
                    if not hits:
                        total['first_none'] += 1
                    guarded = None
                    for j,pair in enumerate(hits):
                        grade = verdict([labels[k] for k in pair])
                        dual_graph = name in sources and all(k in extra for k in pair)
                        novel = (dual_graph and len(set(sum(pair,())))==4 and
                                 check_tracks(*(sources[name][extra[k]] for k in pair)))
                        if dual_graph and not novel:
                            total['repeated_'+grade] += 1
                        else:
                            total['guard_all_'+grade] += 1
                            if guarded is None:
                                guarded = grade
                        total['all_'+grade] += 1
                        if j==0:
                            total['first_'+grade] += 1
                            if grade=='correct':
                                drives.add(frozenset((qrun,peer)))
                                if any(both[k] in opp for k in pair):
                                    total['first_opposite'] += 1
                        if not any(k in extra for k in pair):
                            continue
                        total['added_agreements'] += 1
                        if dual_graph:
                            total['both_graph'] += 1
                            if novel:
                                total['fresh_'+grade] += 1
                    total['guard_first_'+(guarded or 'none')] += 1
                    if guarded=='correct':
                        guarded_drives.add(frozenset((qrun,peer)))
                if name=='e18':
                    reference = drives
                total.update(new_drives=len(drives-reference),lost_drives=len(reference-drives),
                             guard_new=len(guarded_drives-reference),guard_lost=len(reference-guarded_drives))

                total.update(opposite_unique=len(seen),opposite_correct=len(found),distinct_correct=len(drives))
                for k in ('wrong','unknown','first_wrong','first_unknown','all_wrong','all_unknown',
                          'first_opposite','fresh_correct','fresh_wrong','swaps','guard_first_wrong',
                          'guard_all_wrong','guard_first_unknown','guard_all_unknown'):
                    total.setdefault(k,0)
                if total['requests']!=6000 or sum(total['first_'+k] for k in
                        ('correct','wrong','unknown','none'))!=30:
                    raise ValueError('Different opportunity set')
                results[ranking][name+('_request' if replace else '')] = dict(total)
    return results


def evaluate(job,flags,folder,structure,neighbours,depth_cache,labels,baseline):
    cv2.setNumThreads(1)
    bank = Bank(job)
    arms = seed_arms(bank,flags,structure,neighbours)
    sources,scores = graph_arms(bank,job,folder,arms,depth_cache)
    # Decisions frozen; load the reference only in this scorer.
    old,_,_,_,hashes = audit(job)
    ref = json.loads(baseline.read_bytes())
    if (hashes!=ref['inputs'] or any(file_hash(flags/(k+'.npz'))!=v for k,v in ref['flags'].items())):
        raise ValueError('Wrong E18 job')
    ev = Evaluation(job/'data',labels,job/'results/pairs.json')
    if ev.pairs!=bank.keys or ev.cohort!=old['cohort']:
        raise ValueError('Wrong cohort')
    given = given_scores(bank,ev,arms,sources)
    blind = replay(bank,ev,job,arms,sources,scores)
    for k in ('bins','correct','wrong','strict','missed'):
        if given['e18'][k]!=ref['given']['close_dino'][k]:
            raise ValueError('Changed supplied E18 control')
    for ranking in blind:
        for k,v in ref['blind'][ranking]['close_dino'].items():
            if blind[ranking]['e18'].get(k,0)!=v:
                raise ValueError('Changed blind E18 control: '+k)
    inputs = [structure,neighbours,depth_cache,baseline]+[folder/(k+'.npz') for k in ('flat','local','regional','context','untyped')]
    return dict(inputs={p.name:file_hash(p) for p in inputs},given=given,blind=blind)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','flags','folder','structure','neighbours','depth_cache','labels','baseline'):
        p.add_argument(key,type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--out',type=Path)
    choice.add_argument('--check',type=Path)
    args = vars(p.parse_args())
    out,check = args.pop('out'),args.pop('check')
    result = evaluate(**args)
    if check:
        if result!=json.loads(check.read_bytes()):
            raise ValueError('Changed E19 results')
        print('Reproduced E19 and E18 controls.')
    else:
        write(out,result)
        print('Scored',len(result['given']),'arms on E17; E18 controls reproduced.')

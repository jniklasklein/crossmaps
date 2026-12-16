"""E18: score sealed sensor decisions; the only rescue step reading reference poses."""
import argparse
from collections import Counter
import json
from itertools import permutations
import math
from pathlib import Path

import cv2
import numpy as np

from benchmark_alignment import Trial
from collab_geometry import pose_delta
from full_data import file_hash, write
from full_fusion import CONFIG, first_support
from full_rescue import Bank
from full_score import Evaluation, stats
from paired_images import frame
from paired_prepare import ORDER
from summarize_full import audit


def masks(veto, sequence, parts, texture, strict, close):
    """Treat missing support as unknown, not evidence that a seed is correct."""
    votes = sequence.astype(int) + parts + texture
    return dict(original=np.zeros_like(veto), raw=np.ones_like(veto), veto_only=~veto,
                sequence=sequence & ~veto, parts=parts & ~veto, texture=texture & ~veto,
                any_cue=(votes>=1) & ~veto, two_cues=(votes>=2) & ~veto,
                distinctive_no_veto=strict, distinctive=strict & ~veto,
                close=close & ~veto, close_or_parts=(close | parts) & ~veto,
                distinctive_dino=strict & (sequence | parts) & ~veto,
                close_dino=close & (sequence | parts) & ~veto,
                close_views=close & sequence & ~veto, close_parts=close & parts & ~veto,
                close_dino_no_veto=close & (sequence | parts))


def load(bank, folder, mode):
    with np.load(folder/(mode+'.npz'), allow_pickle=False) as data:
        if (data['mode'].item()!=mode or json.loads(data['hashes'].item())!=bank.hashes
                or not np.array_equal(data['indices'],bank.indices)
                or data['flags'].dtype!=bool
                or data['flags'].shape!=(len(bank.indices),{'views':3,'texture':3,'parts':1}[mode])):
            raise ValueError('Missing or mismatched decision flags: '+mode)
        return data['flags'].T


def verdict(values):
    return 'wrong' if False in values else 'unknown' if None in values else 'correct'


def agreements(checks, fits, bank, trial):
    """All potential supports in native order, ignoring any preceding decision."""
    history = []
    for key in checks:
        if key not in fits:
            continue
        q,t = key
        local = bank[t]['T_local_camera'] @ fits[key] @ np.linalg.inv(bank[q]['T_local_camera'])
        for (u,v),prior in history:
            distance,angle = pose_delta(local,prior)
            if (distance<=CONFIG['transform_agreement_translation']
                    and angle<=math.radians(CONFIG['transform_agreement_rotation_deg'])
                    and (trial._distinct_views(bank[u],bank[q]) or trial._distinct_views(bank[v],bank[t]))):
                yield (u,v),key
        history.append((key,local))


def schedules(ev, bank, root, arms):
    trial = Trial(CONFIG,'global',{})
    views = {}
    for key,c in bank.centres.items():
        f = dict(frame(root,c), surfaces=[], T_local_camera=c['camera'])
        trial._cache_features(f)
        views[key] = dict(T_local_camera=c['camera'],_view_thumbnail=f['_view_thumbnail'])
    lanes = bank.blind['links']
    if [(r['query'],r['peer']) for r in lanes] != list(permutations(ORDER,2)):
        raise ValueError('Missing direction')
    valid = set(np.flatnonzero(bank.original)) | set(bank.indices)
    results = {}
    for mode in ('global','dual'):
        counters = {name:Counter() for name in arms}
        undirected = {name:set() for name in arms}
        for lane in lanes:
            order = list(map(tuple,lane['order'][mode]))
            base = {tuple(r['keys']):np.asarray(r['camera']) for r in lane['verified']}
            if len(set(order))!=len(order):
                raise ValueError('Repeated request')
            ids, poses, labels = {}, {}, {}
            for q,t in order:
                key = q,t
                if key in base:
                    pose = base[key]
                else:
                    idx = ev.rows[key] if key in ev.rows else ev.rows[t,q]
                    if idx not in valid:
                        continue
                    ids[key] = idx
                    pose = bank.camera(idx)
                    if key==bank.keys[idx]:
                        pose = np.linalg.inv(pose)
                poses[key] = pose
                labels[key] = (ev.judge(t,q,pose,camera=True)['ok']
                               if q in ev.known and t in ev.known else None)
            combinations = list(agreements(order,poses,views,trial))
            for name,mask in arms.items():
                total = counters[name]
                fits = {k:p for k,p in poses.items() if k not in ids or mask[ids[k]]}
                total['requests'] += len(order)
                total.update(verdict([labels[k]]) for k in fits)
                good = [pair for pair in combinations if all(k in fits for k in pair)]
                total.update('all_'+verdict([labels[k] for k in pair]) for pair in good)
                first = first_support(order,fits,views,trial)
                if bool(first)!=bool(good) or (first and [list(k) for k in good[0]]!=first['pairs']):
                    raise ValueError('First support mismatch')
                if not first:
                    total['first_none'] += 1
                    continue
                grade = verdict([labels[k] for k in good[0]])
                total['first_'+grade] += 1
                if grade=='correct':
                    undirected[name].add(frozenset((lane['query'],lane['peer'])))
                elif grade=='wrong' and len(set(sum(good[0],())))<4:
                    total['wrong_reusing_centre'] += 1
        for name,c in counters.items():
            for field in ('correct','wrong','unknown','first_correct','first_wrong','first_unknown',
                          'first_none','all_correct','all_wrong','all_unknown'):
                c.setdefault(field,0)
            c['distinct_correct'] = len(undirected[name])
        results[mode] = counters
    return results

def evaluate(job, labels, folder):
    cv2.setNumThreads(1)
    bank = Bank(job)
    veto,tested,sequence = load(bank, folder, 'views')
    parts, = load(bank, folder, 'parts')
    texture,strict,close = load(bank, folder, 'texture')
    if np.any(close & ~strict) or np.any(veto & ~tested):
        raise ValueError('Inconsistent decision flags')
    arms = {}
    for name,decisions in masks(veto,sequence,parts,texture,strict,close).items():
        mask = bank.original.copy()
        mask[bank.indices] = decisions
        arms[name] = mask

    # Decision masks are complete before the label-side job or GT is opened.
    score,_,_,final,hashes = audit(job)
    ev = Evaluation(job/'data',labels,job/'results/pairs.json')
    if ev.pairs!=bank.keys or ev.cohort!=score['cohort'] or any(hashes[k]!=v for k,v in bank.hashes.items()):
        raise ValueError('Different E17 job')
    ids = np.array([ev.rows[tuple(p)] for p in ev.ids])
    indices,x,y = np.array(ev.allowed).T
    far = indices[ev.dist[x,y]>=30.]
    raw = set(arms['raw'].nonzero()[0])
    archive = {i:ev.judge(*bank.keys[i],bank.raw[i]) for i in indices if i in raw}
    rows = [archive[i] if i in archive else ev.judge(*bank.keys[i],None) for i in ids]
    missing = [dict(r,ok=False,m=None,deg=None) for r in rows]
    given = {}
    for name,mask in arms.items():
        selected = mask[ids]
        metrics = stats([r if keep else m for keep,r,m in zip(selected,rows,missing)])
        if name in ('raw','original'):
            old = score['registration']['layout' if name=='original' else 'pre_gate']
            if metrics['rows']!=old['rows']:
                raise ValueError('Changed E17 supplied-pair score')
        del metrics['rows']
        added = mask & ~bank.original
        metrics.update(added=int(added.sum()),
                       added_archive=dict(Counter(verdict([archive[i]['ok'] if i in archive else None])
                                                  for i in np.flatnonzero(added))),
                       far=int(np.sum(mask[far])), unlabelled=int(mask.sum()-mask[indices].sum()))
        given[name] = metrics

    blind = schedules(ev,bank,job/'data',arms)
    for mode,c in blind.items():
        ref = final['blind'][mode+'_layout']
        for field in ('requests','correct','wrong','unknown','first_correct','first_wrong',
                      'first_unknown','first_none'):
            if c['original'][field]!=ref.get(field,0):
                raise ValueError('Changed E17 replay: '+field)

    return dict(pairs=len(bank.keys), rejected=len(bank.indices), tested=int(tested.sum()),
                conflicts=int(veto.sum()), far_pairs=len(far), given=given, blind=blind,
                inputs=hashes, flags={m:file_hash(folder/(m+'.npz'))
                                     for m in ('views','texture','parts')})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('job','labels','folder'):
        p.add_argument(key,type=Path)
    choice = p.add_mutually_exclusive_group(required=True)
    choice.add_argument('--out',type=Path)
    choice.add_argument('--check',type=Path)
    args = p.parse_args()
    result = evaluate(args.job,args.labels,args.folder)
    if args.check:
        if result!=json.loads(args.check.read_bytes()):
            raise ValueError('Different E18 aggregate')
        print('Reproduced E18 aggregate and E17 controls.')
    else:
        write(args.out,result)
    for name,row in result['given'].items():
        print(name, row['correct'],row['wrong'],row['far'],row['bins']['macro'])
        for mode,table in result['blind'].items():
            print(' ',mode,dict(table[name]))

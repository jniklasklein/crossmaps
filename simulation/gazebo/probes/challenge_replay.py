"""E11 paired, offline end-of-survey comparisons; references only for grading."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from challenge_cache import freeze, thaw, encode
from challenge_fallback import challenge
from challenge_history import RobustHistory
import s3e_replay as e9
from s3e_replay import ev, sparse, e8
from transfer_score import bind, references


def revise(frames, records, poses, veto):
    """Only revisit actual historical scene vetoes. Preserve raw and depth."""
    guard = RobustHistory(frames)
    withdrawn, audits = set(), []
    for (q,t),row in veto.items():
        if not row['scene'] or row['pair']:
            continue
        evidence = guard.assess(frames[q]['id'],frames[t]['id'],poses[q,t])
        audits.append(dict(pair=[q,t], attempts=evidence['challenges'], retained=evidence['veto']))
        if not evidence['veto']:
            withdrawn.add((q,t))
    new = []
    for ids,T,flags in records:
        keep = list(flags)
        if 'scene' in keep and all(not veto[p]['scene'] or p in withdrawn for p in (ids[:2],ids[2:])):
            keep.remove('scene')
        new.append((ids,T,keep))
    return new,dict(audits=audits, local_checks=len(guard.local_checks), withdrawn=len(withdrawn))


def decide(frames, bank):
    order,records,edges,veto,poses = thaw(frames,bank)
    visits = sparse.clusters(frames)
    revised,audit = revise(frames,records,poses,veto)
    dino = e8.similarity([f['global_descriptor'] for f in frames])
    directory = e8.Directory(frames,visits,dino,e8.material_score(frames,dino))
    schedules = dict(full=order,cold=e8.cold_start(order,directory.robots,visits))
    results = {}
    for start,schedule in schedules.items():
        arms = {}
        for tag,trace in [('original',records),('revised',revised)]:
            if tag=='revised' and not audit['withdrawn']:
                arms[tag] = arms['original']
                continue
            blocked,coherent = e8.compile_round(trace,edges,schedule,visits)
            hits = sparse.filter_records(trace,schedule)
            loops = e8.supports(edges,{0:coherent},visits,frames)[0]['uncertain']
            base = e8.first(loops,edges,schedule)
            checked = {p:poses[p] for p in schedule if p in poses}
            choices,_ = e8.candidates(directory,set(range(len(frames))),schedule,blocked,
                                      coherent,edges,base,checked,start=='cold')
            raw = e8.first(hits['raw'],edges,schedule)
            selected = {k:{link:e8.covers(edges,i) for link,i in v.items()}
                        for k,v in (('raw',raw),('direct',choices['direct']),('strict',choices['reuse']))}
            extra,diag = challenge(frames,visits,poses,edges,schedule,coherent,hits['raw'])
            for k,chosen in extra.items():
                selected[k] = chosen | selected['strict']
            arms[tag] = dict(blocked=len(blocked), raw=len(hits['raw']), coherent=len(coherent),
                             diagnostics=diag, picks={k:[dict(link=l,pairs=ps) for l,ps in sorted(a.items())]
                                                     for k,a in selected.items()})
        results[start] = dict(checks=len(schedule),verified=sum(p in poses for p in schedule),**arms)
    return dict(order=[f['id'] for f in frames], binding=bank['binding'], audit=audit, results=results)


def check_control(result, packet):
    for k,out in result['results'].items():
        baseline = packet['results'][k]
        original = out['original']
        if (out['checks'] != baseline['checks'] or out['verified'] != baseline['verified']
                or original['blocked'] != baseline['blocked'] or original['coherent'] != baseline['coherent']):
            raise ValueError('Different baseline evidence')
        for here,there in [('strict','reuse'),('direct','direct')]:
            pairs = [list(p['pairs'][0]+p['pairs'][1]) for p in original['picks'][here]]
            if sorted(pairs)!=sorted(baseline['picks'][there]):
                raise ValueError('Different baseline decisions')

def grade(ref, q, t, fit):
    if ref[q] is None or ref[t] is None:
        return 'unscored'
    gt = np.linalg.inv(ev.rigid(ref[t])) @ ev.rigid(ref[q])
    return 'correct' if ev.grade(ev.error(fit['T_target_source'],gt)) else 'wrong'


def score(result, bank, ref, grader=grade):
    ids = result['order']
    grades = {tuple(p):grader(ref,ids[p[0]],ids[p[1]],dict(ok=True,T_target_source=ev.rigid(T)))
              for p,T in bank['poses']}
    for row in result['results'].values():
        for arm in ('original','revised'):
            for picks in row[arm]['picks'].values():
                for link in picks:
                    outcomes = {grades[tuple(p)] for p in link['pairs']}
                    link['outcome'] = ('wrong' if 'wrong' in outcomes else
                                       'unscored' if 'unscored' in outcomes else 'correct')
    result['fits'] = dict(Counter(grades.values()))
    return result


def compare(frames, grid, order, ref, grader=grade):
    with ev.worker_settings(len(frames)):
        bank = freeze(frames,grid,order)
        r = decide(frames,bank)
    return score(r,bank,ref,grader)


def recording(folder, cache, baseline):
    packet = json.loads((baseline/'replay.json').read_bytes())
    frames, _ = e9.survey(bind(folder,packet))
    bank = json.loads(cache.read_bytes())
    if (bank['code'] != e9.policy() or bank['replay_sha256'] != ev.sha(baseline/'replay.json')):
        raise ValueError('Different E10 decision file or code')
    with ev.worker_settings(len(frames)):
        result = decide(frames,bank)
    check_control(result,packet)
    if ev.sha(folder/'adapter.json') != ev.sha(baseline/'adapter.json'):
        raise ValueError('Different adapter')
    ref = dict(references(folder,json.loads((baseline/'adapter.json').read_bytes())))['reference']
    return score(result,bank,ref)


def run(group, folder, out, cache=None, workers=4):
    if out.exists():
        raise FileExistsError(out)
    code = e9.policy()
    cases = {}
    screen = Counter()
    if group=='e10':
        baseline = Path(__file__).resolve().parents[1]/'baselines/object-guided-transfer-20261215'
        for scene in ('room0','room1','roman'):
            cases[scene] = recording(folder/scene,cache/(scene+'-cache.json'),baseline/scene)
            print(scene, cases[scene]['results']['full']['revised']['picks'],flush=True)
    elif group in ('terminal','trios'):
        import challenge_aliases as aliases
        import challenge_trios as trios
        frames,grid = aliases.load(folder)
        reference = aliases.reference(folder,frames)
        source = trios if group=='trios' else aliases
        for name,views,sub,order in source.cases(frames,grid):
            if group=='trios':
                screen.update(cases=1, checks=len(order),
                              verified=sum(bool(sub[p]['ok']) for p in order))
                if not trios.potential(views,sub,order):
                    continue
                screen['eligible'] += 1
            cases[name] = compare(views,sub,order,reference)
    elif group=='annex':
        import challenge_aliases as aliases
        for name,views,grid,order,ref in aliases.annex_cases(folder,cache):
            cases[name] = compare(views,grid,order,ref)
    else:
        import challenge_twins as twin
        source = twin
        if group=='twin_trios':
            import challenge_twin_trios as source
        for name,views,grid,order,ref in source.cases(folder,workers=workers):
            cases[name] = compare(views,grid,order,ref,twin.grade)
            cases[name]['receipt'] = ref.receipt
            print(name,cases[name]['fits'],flush=True)
    if not cases or e9.policy()!=code:
        raise ValueError('Empty experiment or changed source')
    with out.open('x') as stream:
        stream.write(encode(dict(code=code,group=group,screen=screen,cases=cases))+'\n')
    for arm in ('original','revised'):
        rows = [r['results']['full'][arm]['picks'] for r in cases.values()]
        print(group,arm,{k:dict(Counter(p['outcome'] for row in rows for p in row[k])) for k in rows[0]})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['e10','terminal','annex','twins','trios','twin_trios'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    run(**vars(parser.parse_args()))

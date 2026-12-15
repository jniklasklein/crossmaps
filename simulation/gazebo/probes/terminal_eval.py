"""Frozen terminal transfer: cold directed opportunities vs scheduled confirmations.

Each requesting rover sees only the received prefix of a particular peer.
Top 2 per peer is not top 2 per fleet. Full-prefix context is a reference,
not a protocol or a claim that auxiliary views were free to transfer.
"""
import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import permutations
import hashlib
import json
from pathlib import Path
import time

import cv2
import numpy as np

from alignment_pairs import APP, MATCHER, SCORING, all_pairs, geometry, sha, worker_settings
from annex_negative import CONFIG
from annex_score import VERIFY
from benchmark_alignment import grade
from benchmark_alignment_aliases import episodes
from benchmark_alignment_peer import first_promotions
from collab_backend import plain
from collab_context_history import MajorityHistory
from collab_evaluation import error, rigid
from collab_retrieval_exchange import _GlobalIndex
from maze_context_depth import Depth

CACHE = 'terminal-grid.jsonl'
ARMS = ('raw','pair','scene','depth','union')
HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent/'baselines/object-guided-context-20261215/sources.sha256'


def policy():
    """Reject changes to the earlier benchmark gates, including dependencies."""
    files = [APP/f for f in (*MATCHER,'collab_context_clearance.py','collab_context_history.py',
             'collab_scene_context.py','collab_backend.py','collab_evaluation.py')]
    files += [HERE/f for f in ('alignment_pairs.py','annex_score.py','annex_negative.py',
              'benchmark_alignment.py','benchmark_alignment_aliases.py','benchmark_alignment_peer.py',
              'maze_context_depth.py')]
    expected = {p:h for h,p in (s.split() for s in BASELINE.read_text().splitlines())}
    hashes = {str(f.relative_to(APP.parent)):sha(f) for f in files}
    if any(expected[k]!=v for k,v in hashes.items()):
        raise ValueError('Frozen verifier, scene guard or first promotion gates changed')
    return hashes


def fingerprint(frames):
    order = [(f['id'],f['robot_id'],geometry._measured_key(f).hex()) for f in frames]
    if not order or len(set(k for k,_,_ in order))!=len(order):
        raise ValueError('Need distinct captures')
    return dict(order=plain(order),verifier=VERIFY,code=policy(),
                numpy=np.__version__,opencv=cv2.__version__)


def freeze(folder,frames,workers):
    stamp = fingerprint(frames)
    pairs = list(all_pairs(frames))
    def check(pair):
        a,b = pair
        return [a['id'],b['id'],plain(geometry.verify_rgbd(a,b,**VERIFY))]
    start = time.monotonic()
    with (folder/CACHE).open('xb') as stream, worker_settings(len(frames)), \
            ThreadPoolExecutor(max_workers=workers) as pool:
        h = hashlib.sha256()
        def write(row):
            payload = (json.dumps(row,allow_nan=False,separators=(',',':'))+'\n').encode()
            stream.write(payload)
            h.update(payload)
        write(stamp)
        for i,row in enumerate(pool.map(check,pairs),1):
            write(row)
            if i%100==0 or i==len(pairs):
                stream.flush()
                print(f'{i}/{len(pairs)} blind checks · {time.monotonic()-start:.1f} s',flush=True)
        if fingerprint(frames)!=stamp:
            raise ValueError('Input or verifier changed during freeze')
        write(dict(digest=h.hexdigest()))


def read_grid(folder,frames):
    """Match original chronological (later, earlier) order and every byte."""
    digest = hashlib.sha256()
    grid = {}
    with (folder/CACHE).open('rb') as stream:
        def read():
            b = stream.readline()
            digest.update(b)
            return json.loads(b)
        if read()!=fingerprint(frames):
            raise ValueError('Different captures, order or code')
        for q,t in all_pairs(frames):
            a,b,fit = read()
            if ((a,b)!=(q['id'],t['id']) or type(fit['ok']) is not bool
                    or (fit['ok'] and 'T_target_source' not in fit)):
                raise ValueError('Invalid native evidence or pair order')
            for key in ('T_target_source','T_ransac_target_source','T_icp_target_source'):
                if key in fit:
                    fit[key] = rigid(fit[key])
            grid[a,b] = fit
        if json.loads(stream.readline())!={'digest':digest.hexdigest()} or stream.read(1):
            raise ValueError('Modified measurements')
    return grid


def jobs(frames):
    """Rank against each other peer independently, using FP16 summaries only."""
    indices = defaultdict(_GlobalIndex)
    result = []
    for frame in frames:
        robot,q = frame['robot_id'],frame['id']
        index = indices[robot]
        index.add(frame)
        for peer,bank in sorted(indices.items()):
            if peer!=robot:
                ranked = index.rank(q,bank,'global')
                if len(ranked)!=len(bank.features):
                    raise ValueError('Incompatible descriptor')
                result.extend((q,t) for t,_ in ranked[:2])
    return result


def promote(frames,grid,checks):
    """One directed pair only. Return (1-based position, active pairs) or None."""
    if not checks:
        return None
    ids = {frame['id']:frame['robot_id'] for frame in frames}
    lanes = {(ids[q],ids[t]) for q,t in checks}
    if len(lanes)!=1 or len(checks)!=len(set(checks)):
        raise ValueError('Expected unique checks on one directed rover pair')
    (requester,peer), = lanes
    if requester==peer:
        raise ValueError('Expected distinct rovers')
    arm = dict(checks=[dict(source=q,target=t,time_s=i) for i,(q,t) in enumerate(checks,1)])
    result = first_promotions(arm,frames,CONFIG,grid).get(requester)
    if result and (len(result[1])<2 or any(not grid[p]['ok'] for p in result[1])):
        raise ValueError('Unverified activation')
    return result


def context(frames,grid):
    sources = {}
    for f in frames:
        if sources.setdefault(f['robot_id'],f['source_id'])!=f['source_id']:
            raise ValueError('Mixed sessions on one rover')
    if len(sources)!=len(set(sources.values())):
        raise ValueError('Rovers must have independent origins')
    idx = {f['id']:i for i,f in enumerate(frames)}
    scene,depth = MajorityHistory(frames),Depth(frames)
    decisions = {}
    for (q,t),fit in grid.items():
        if not fit['ok']:
            continue
        if idx[q]<=idx[t]:
            raise ValueError('Only earlier remote targets are eligible')
        T = fit['T_target_source'].copy()
        row = scene.assess(q,t,T)
        test = depth.check(idx[q],idx[t],T)
        if not np.array_equal(T,fit['T_target_source']):
            raise ValueError('Guard altered fit')
        decisions[q,t] = dict(pair=row['pair_veto'],scene=row['veto'],depth=test['veto'],
                              union=row['veto'] or test['veto'],tiles=test['tiles'],
                              extra=row['extra'],tested=row['pair_tested'])
    return decisions


def blind(frames,grid,veto):
    """Freeze scheduled first events and all two-fit opportunities before grading."""
    data = {f['id']:f for f in frames}
    if set(veto)!={k for k,v in grid.items() if v['ok']}:
        raise ValueError('Different context and checker cohorts')
    def split(keys):
        lanes = defaultdict(list)
        for q,t in keys:
            lanes[data[q]['robot_id'],data[t]['robot_id']].append((q,t))
        return lanes

    schedule = split(jobs(frames))
    pairs = split(grid)
    decisions = {}
    for lane in permutations(sorted({f['robot_id'] for f in frames}),2):
        picked = schedule[lane]
        bank = [dict(f) for f in frames if f['robot_id'] in lane]
        native = {p:grid[p] for p in pairs[lane] if grid[p]['ok']}
        cases,active = 0,[]
        if len(native)>1:
            for a,b,success,_ in episodes(bank,CONFIG,native):
                cases += 1
                if success:
                    active.append((a,b))
        if cases!=len(native)*(len(native)-1)//2:
            raise ValueError('Expected every isolated two-check opportunity')
        events = {}
        for mode in ARMS:
            checks = {p:(dict(grid[p],ok=False,reason='withheld') if veto.get(p,{}).get(mode)
                         else grid[p]) for p in picked}
            events[mode] = promote(bank,checks,picked)
        decisions[lane] = dict(all_pairs=pairs[lane],picked=picked,cases=cases,
                               active=active,events=events)
    return decisions


def connectivity(robots,lanes):
    """Undirected projection of correctly activated directions, not consensus."""
    links = {tuple(sorted(pair)) for pair in lanes}
    components = [{k} for k in robots]
    for a,b in links:
        group = next(g for g in components if a in g)
        other = next(g for g in components if b in g)
        if group is not other:
            components.remove(other)
            group.update(other)
    return dict(correct_links=len(links),components=len(components),
                largest_component=max(map(len,components)))


def judge(frames,grid,veto,decisions,labels):
    """Score only frozen observations. Room ID is a diagnostic, not a threshold."""
    idx = {f['id']:i for i,f in enumerate(frames)}
    if set(idx)!=set(labels):
        raise ValueError('Truth inventory does not match the scored frames')
    poses = {key:rigid(row['T_world_camera']) for key,row in labels.items()}
    errors = {(q,t):error(grid[q,t]['T_target_source'],np.linalg.inv(poses[t])@poses[q])
              for q,t in veto}
    correct = {p for p,delta in errors.items() if grade(delta)}

    def index(p):
        return [idx[p[0]],idx[p[1]]]

    def count(attempts,denied):
        keys = attempts - denied
        return dict(checks=len(attempts),passing=len(keys & errors.keys()),correct=len(keys & correct),
                    wrong=len(keys & (errors.keys()-correct)),correct_queries=len({q for q,t in keys & correct}))

    def event(row):
        if not row:
            return None
        pos,pairs = row
        return dict(at_check=pos,active=list(map(index,pairs)),correct=all(p in correct for p in pairs))

    def breakdown(branch,mode):
        all_keys = {p for b in branch for p in b['all_pairs']}
        scheduled = {p for b in branch for p in b['picked']}
        denied = {p for p in all_keys if veto.get(p,{}).get(mode)}
        isolated = dict(both_correct=0,both_wrong=0,mixed=0)
        for b in branch:
            for a,c in b['active']:
                if a not in denied and c not in denied:
                    kind = ('both_wrong','mixed','both_correct')[int(a in correct)+int(c in correct)]
                    isolated[kind] += 1
        first = [event(b['events'][mode]) for b in branch]
        ok = sum(1 for x in first if x and x['correct'])
        bad = sum(1 for x in first if x and not x['correct'])
        return dict(all_fits=count(all_keys,denied),scheduled_fits=count(scheduled,denied),
                    isolated=isolated,first=dict(correct=ok,wrong=bad,missing=len(branch)-ok-bad))

    def stats(branch):
        return dict(directions=len(branch),isolated_cases=sum(b['cases'] for b in branch),
                    arms={mode:breakdown(branch,mode) for mode in ARMS})

    lanes = []
    for (q,t),b in decisions.items():
        lanes.append(dict(requester=q,peer=t,**stats([b]),
                          jobs=list(map(index,b['picked'])),
                          cold_promotions=[[index(a),index(c)] for a,c in b['active']],
                          first={k:event(v) for k,v in b['events'].items()}))
    fleets = []
    robots = sorted({f['robot_id'] for f in frames})
    for n in range(2,len(robots)+1):
        ids = robots[:n]
        selected = {k:b for k,b in decisions.items() if set(k)<=set(ids)}
        result = stats(list(selected.values()))
        # A site is visited asynchronously. A direction may have no earlier
        # observation of that site, even when the reverse direction can match.
        eligible = dict(same_site=0,correct_fit=0,isolated_correct=0,scheduled_isolated_correct=0)
        for b in selected.values():
            eligible['same_site'] += any(labels[q]['room']==labels[t]['room'] for q,t in b['all_pairs'])
            eligible['correct_fit'] += not correct.isdisjoint(b['all_pairs'])
            valid = [case for case in b['active'] if correct.issuperset(case)]
            eligible['isolated_correct'] += bool(valid)
            checked = set(b['picked'])
            eligible['scheduled_isolated_correct'] += any(checked.issuperset(case) for case in valid)
        for mode,arm in result['arms'].items():
            links = [k for k,b in selected.items() if b['events'][mode]
                     and correct.issuperset(b['events'][mode][1])]
            arm['connectivity'] = connectivity(ids,links)
        fleets.append(dict(robots=ids,frames=sum(f['robot_id'] in ids for f in frames),
                           eligible_directions=eligible,**result))
    diagnostics = [dict(pair=index(p),correct=p in correct,error_m_deg=errors[p],veto=v,
                        different_site=labels[p[0]]['room']!=labels[p[1]]['room'])
                   for p,v in veto.items()]
    return dict(fleets=fleets,lanes=lanes,diagnostics=diagnostics)


def evaluate(folder,out):
    import terminal_data

    if out.exists():
        raise FileExistsError(out)
    def sources():
        files = [Path(__file__),HERE/'terminal_data.py',APP/'collab_retrieval_exchange.py']
        hashes = {f.name:sha(f) for f in files}
        features = [(f.name,sha(f)) for f in sorted((folder/'features').glob('*.npz'))]
        return dict(code=policy(),experiment=hashes,grid=sha(folder/CACHE),
                    features=hashlib.sha256(json.dumps(features).encode()).hexdigest())

    receipt = sources()
    frames = terminal_data.load(folder)
    grid = read_grid(folder,frames)
    print(len(grid),'native checks;',sum(d['ok'] for d in grid.values()),'passes',flush=True)
    veto = context(frames,grid)
    decisions = blind(frames,grid,veto)
    receipt['truth'] = sha(folder/'truth.json')
    result = judge(frames,grid,veto,decisions,terminal_data.truth(folder,frames))
    if receipt!=dict(sources(),truth=sha(folder/'truth.json')):
        raise ValueError('Changed measurements, code or labels during replay')
    report = dict(scope=__doc__,receipt=receipt,config=CONFIG,verifier=VERIFY,scoring=SCORING,
                  indices='Zero-based receipt indices [query,earlier remote]; first at 1-based check within lane',
                  order=[f['id'] for f in frames],**result)
    with out.open('x') as stream:
        json.dump(plain(report),stream,indent=2,allow_nan=False)
        stream.write('\n')
    for row in result['fleets']:
        print('Rovers',row['robots'],'isolated',row['isolated_cases'])
        for key,data in row['arms'].items():
            print(key,data)


if __name__=='__main__':
    import terminal_data

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--workers',type=int,default=5)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze',action='store_true')
    mode.add_argument('--out',type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    if args.freeze:
        freeze(args.folder,terminal_data.rgbd(args.folder),args.workers)
    else:
        evaluate(args.folder,args.out)

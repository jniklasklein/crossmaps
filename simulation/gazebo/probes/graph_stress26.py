"""E26 stress transfer: budgeted bilateral challenges on archived RGB-D visits.

Each pair talks only after its local survey has closed. No clock prefix claim,
fleet oracle, site identifiers or inter-robot pose. A memoized native fit can
be inspected only after buying that pair's evidence. No truth in the policy.
"""
import argparse
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
from itertools import combinations
import json
import math
from pathlib import Path
import struct

import cv2
import numpy as np

import terminal_eval as ev
import terminal_data as td
import terminal_sparse as sparse
from terminal_active import Directory, material_score, similarity, unique
from terminal_drift import drift
from terminal_wire import encode, pack, unpack, split_pair
from collab_retrieval_exchange import _encode_evidence, _decode_evidence, _FRAGMENT, _HEADER
from collab_scene_context import assess


ARMS = ('geometry', 'parts', 'passive', 'adaptive')
MEMORY = ('passive_memory', 'adaptive_memory')
MIB = 1024**2
BUDGETS = (1, 2, 4, 8, None)


def message(kind, header, nbytes=0):
    """E5 IPv4+UDP and fragment allowance on serialized application payloads."""
    n = 4 + len(encode([kind, header])) + nbytes
    return n + _HEADER * math.ceil(n/_FRAGMENT)


def color_vector(frame):
    hsv = cv2.cvtColor(frame['rgb'][::4,::4], cv2.COLOR_BGR2HSV)
    h = cv2.calcHist([hsv], [0,1], (hsv[:,:,1]>48).astype(np.uint8),
                     [18,4], [0,180,0,256]).ravel()
    return np.sqrt(h/max(h.sum(),1.)).astype('<f2')


def assets(frames):
    """Lossless RGB-D and E5 part codec. Pose lives in the directory only.

    Use a constant identity in the existing evidence container so the same
    encoded sensor packets are valid for every injected odometry realization.
    """
    images, parts, remote, digests = [], [], [], []
    for f in frames:
        image = _encode_evidence(dict(f, T_local_camera=np.eye(4)))
        check = _decode_evidence(image)
        if any(not np.array_equal(f[k], check[k], equal_nan=True) for k in ('K','rgb','depth')):
            raise ValueError('Different RGB-D evidence')
        nodes = pack(f, sparse=False)
        remote.append(unpack(nodes))
        images.append(len(image))
        parts.append(len(nodes))
        digests.append(hashlib.sha256(image + nodes).hexdigest())
    return images, parts, remote, digests


def directory(frames, costs):
    """Charge both owners' catalogs, including material and exact asset sizes."""
    summaries = []
    for i,f in enumerate(frames):
        meta = encode([f['id'], f['robot_id'], f['feature_space_id'], f['arrival_s'],
                       f['depth'].shape, costs[0][i], costs[1][i]])
        arrays = (np.asarray(f['K'], '<f8'), np.asarray(f['T_local_camera'], '<f8'),
                  np.asarray(f['global_descriptor'],'<f2'), color_vector(f))
        if tuple(a.shape for a in arrays) != ((3,3),(4,4),(384,),(72,)):
            raise ValueError('Unexpected packet dimensions')
        packet = struct.pack('!I', len(meta)) + meta + b''.join(a.tobytes() for a in arrays)
        summaries.append(message('index', f['robot_id'], len(packet)))
    return summaries


def split_decision(frames, remote, q, t, fit):
    """Local query owner has the target image and decoded target parts."""
    a,b = frames[q],frames[t]
    T = fit['T_target_source']
    direct, _, _ = split_pair(a,b,a | remote[q],b | remote[t],T)
    if direct != assess(a,b,T)['veto']:
        raise ValueError('Different decision on transmitted parts')
    return direct


def prepare(frames, grid, on_demand=None):
    costs = assets(frames)
    images, parts, remote, digests = costs
    dino = similarity([f['global_descriptor'] for f in frames])
    material = material_score(frames, dino)
    ids = {f['id']:i for i,f in enumerate(frames)}
    class Fits(dict):
        def __missing__(self, p):
            if on_demand is None or p[0]<=p[1]:
                raise KeyError(p)
            self[p] = on_demand(p)
            return self[p]

    fits = Fits({(ids[a],ids[b]): fit for (a,b),fit in grid.items()})
    if any(q<=t for q,t in fits):
        raise ValueError('Need later-to-earlier grid')
    # A reply bundles the image, the optional part payload and length fields.
    replies = [{i:message('view', [f['id'],images[i],parts[i] if scene else 0],
                          images[i]+(parts[i] if scene else 0)) for i,f in enumerate(frames)}
               for scene in (False,True)]

    @lru_cache(None)
    def veto(q,t):
        return split_decision(frames, remote, q, t, fits[q,t])

    return dict(costs=costs, fits=fits, replies=replies, veto=veto, dino=dino,
                material=material, digest=hashlib.sha256(encode(digests)).hexdigest())


def evidence_cost(ids, pair, image_size):
    # Same size on a failure; two 3x4 double poses reserved for final certificate.
    keys = [ids[k] for k in pair]
    return (message('get', keys)+image_size+
            message('receipt',keys,struct.calcsize('!B24d')))


class Survey:
    def __init__(self, frames, bank):
        self.frames = frames
        self.bank = bank
        self.dir = Directory(frames, sparse.clusters(frames), bank['dino'], bank['material'])
        self.sizes = directory(frames,bank['costs'])
        self.promotes = lru_cache(None)(self._promotes)
        self.witness = lru_cache(None)(self._witness)

    def _promotes(self, first, last):
        """Cold two-check promotion, not a new tolerance or fleet cycle."""
        keys = [tuple(self.dir.ids[k] for k in p) for p in (first,last)]
        views = [self.frames[i] for i in first+last]
        grid = {k:self.bank['fits'][p] for k,p in zip(keys,(first,last))}
        pick = ev.promote(views, grid, keys)
        return bool(pick and set(pick[1])==set(keys))

    def _witness(self, pair):
        """Only same-visit alternatives. No other visit or sensor is exposed."""
        v = self.dir.visits
        allowed = set(self.dir.members[v[pair[0]]]+self.dir.members[v[pair[1]]])
        T = self.bank['fits'][pair]['T_target_source']
        return [(p,coverage) for p,coverage,_ in self.dir.options(pair,T,set(),allowed,set())]

    def schedule(self, allowed):
        """Both owners see only transmitted rows in their bilateral archive."""
        if len({self.dir.robots[i] for i in allowed})!=2:
            raise ValueError('Bilateral test only')
        visits = {self.dir.visits[k] for k in allowed}
        if any(not set(self.dir.members[k]) <= set(allowed) for k in visits):
            raise ValueError('Cannot remove a partial visit')
        dino = self.dir.dino
        primary = []
        for q in allowed:
            remote = [t for t in allowed if t<q and self.dir.robots[t]!=self.dir.robots[q]]
            remote.sort(key=lambda t:(-dino[q,t],self.dir.ids[t]))
            primary.extend((q,t) for t in remote[:2])
        primary.sort(key=lambda p:(-dino[p], p))
        return primary, visits

    def replay(self, allowed, primary, visits, arm):
        """Charge a monotone request prefix, stop at first successful certificate.

        A contacted pair can spend one independent witness challenge per
        successful seed. Passive and adaptive get precisely the same menu.
        """
        d = self.dir
        uses_parts = arm != 'geometry'
        gated = arm not in ('geometry','parts')
        memory = arm.endswith('_memory')
        contradicted = set()
        payload = self.bank['replies'][int(uses_parts)]
        allowed = set(allowed)
        cached, checked = set(),set()
        passed = defaultdict(list)
        journal = []
        index = sum(self.sizes[k] for k in allowed)
        admissible = {}

        def area(p):
            return tuple(d.visits[i] for i in p)

        def admissible_pair(p):
            a = tuple(sorted(area(p)))
            if a not in admissible:
                score,rival = d.rivals(a,visits)[1]
                # Main arms treat a missing rival as neutral; the strict
                # diagnostic requires an actual competing place.
                admissible[a] = ((rival is None and arm!='strict_memory')
                                 or unique(score,rival))
            return admissible[a]

        def extra(p):
            return 0 if p[1] in cached else payload[p[1]]

        def challenge(seed):
            menu = [(pair,view) for pair,view in self.witness(seed)
                    if pair not in checked and set(pair)<=allowed]
            if not menu:
                return None
            if not arm.startswith('adaptive'):
                return min(menu,key=lambda r:(-d.dino[r[0]],r[0]))[0]
            other = [k for k in sorted(allowed) if d.visits[k] not in area(seed)]

            def priority(row):
                pair,view = row
                rival = d.dino[list(pair)][:,other].max() if other else 1.
                image = float(d.dino[pair])
                gain = max(0.,image-float(rival))
                value = view*(1+gain/.05)/evidence_cost(d.ids,pair,extra(pair))
                return -value,-image,pair
            return min(menu,key=priority)[0]

        def check(p, followup):
            if (p is None or p in checked or (gated and not admissible_pair(p))
                    or tuple(sorted(area(p))) in contradicted):
                return None,False
            spent = evidence_cost(d.ids,p,extra(p))
            checked.add(p)
            cached.add(p[1])
            ok = self.bank['fits'][p]['ok']
            if ok and uses_parts and self.bank['veto'](*p):
                ok = False
                if memory:
                    # Remember an already paid, contradictory surface check for
                    # this visit pair, in both directions. No retrospective veto.
                    contradicted.add(tuple(sorted(area(p))))
            journal.append((spent,p,followup,bool(ok)))
            if ok:
                for seed in passed[area(p)]:
                    if len(set(seed+p))==4 and self.promotes(seed,p):
                        return (seed,p),True
                passed[area(p)].append(p)
            return None,ok

        winner = None
        for p in primary:
            winner,ok = check(p,False)
            if winner:
                break
            if ok:
                winner,_ = check(challenge(p),True)
                if winner:
                    break
        return index,journal,winner


def capped(trace, mib):
    """Whole transactions, no retries or knowledge of the overshooting fit."""
    index,journal,winner = trace
    limit = mib*MIB if mib is not None else math.inf
    if index>limit:
        return 0,[],None
    total = index
    for i,(cost,*_) in enumerate(journal):
        if total+cost>limit:
            return total,journal[:i],None
        total += cost
    return total,journal,winner


def decide(survey, groups, arms=ARMS):
    """Memoize identical retained bilateral inputs across four-owner cuts."""
    records = {}
    refs = []
    for key,allowed in groups:
        if allowed not in records:
            schedule = survey.schedule(allowed)
            records[allowed] = {arm:survey.replay(allowed,*schedule,arm) for arm in arms}
        refs.append((key,records[allowed]))
    return refs


def verdict(labels):
    if 'wrong' in labels:
        return 'wrong'
    return 'correct' if all(v=='correct' for v in labels) else 'unknown'


def summarize(groups, judges):
    rows = []
    arms = tuple(groups[0][1])
    for mib in BUDGETS:
        metrics = {arm:Counter() for arm in arms}
        changes = {arm:Counter() for arm in arms if arm!='passive'}
        for key,traces in groups:
            outcomes = {}
            for arm,trace in traces.items():
                m = metrics[arm]
                spent,seen,pick = capped(trace,mib)
                if mib is not None and spent>mib*MIB:
                    raise ValueError('Overspent')
                m.update(bytes=spent, checks=len(seen), challenges=sum(r[2] for r in seen))
                judge = judges[key]
                seen_pass = {p for _,p,_,ok in seen if ok}
                if pick and not set(pick)<=seen_pass:
                    raise ValueError('Unpaid confirmation')
                for p in seen_pass:
                    m['fits_'+judge(p)]+=1
                outcome = verdict([judge(p) for p in pick]) if pick else 'defer'
                outcomes[arm] = outcome
                m[outcome]+=1
            for arm,matrix in changes.items():
                matrix[outcomes['passive']+'->'+outcomes[arm]]+=1
        rows.append(dict(mib=mib, count=len(groups), metrics=metrics, versus_passive=changes))
    return rows


def terminal(folder, count, seed0=0, scale=1, isolated=False):
    if count<1 or seed0<0:
        raise ValueError('Need a positive number of drift draws and non-negative start seed')
    frames = td.load(folder)
    grid = ev.read_grid(folder, frames)
    bank = prepare(frames, grid)
    cuts = [] if isolated else list(sparse.cuts())
    groups = []
    if isolated:
        # All cross-owner pairs of single visits, selected without labels.
        visits = sparse.clusters(frames)
        for i,j in combinations(sorted(set(visits)),2):
            if frames[i]['robot_id']!=frames[j]['robot_id']:
                groups.append(((i,j),tuple(k for k,v in enumerate(visits) if v in (i,j))))
    for k,(_,_,_,omit) in enumerate(cuts):
        for link in sparse.LINKS:
            pair = {td.FLEET[i] for i in link}
            allowed = tuple(i for i,f in enumerate(frames)
                            if f['robot_id'] in pair and (f['robot_id'],f['index']//16) not in omit)
            groups.append(((k,link),allowed))
    blind = []
    receipt = hashlib.sha256()
    for seed in range(seed0,seed0+count):
        survey = Survey(drift(frames,seed,scale),bank)
        if isolated and survey.dir.visits!=visits:
            raise ValueError('Different visit grouping under drift')
        decisions = decide(survey, groups, ARMS+MEMORY+(('strict_memory',) if isolated else ()))
        receipt.update(encode(decisions))
        blind.extend(decisions)
        print('Terminal sealed seed',seed,flush=True)
    truth = td.truth(folder,frames)

    @lru_cache(None)
    def judge(p):
        q,t = [frames[k]['id'] for k in p]
        T = np.linalg.inv(truth[t]['T_world_camera']) @ truth[q]['T_world_camera']
        return 'correct' if ev.grade(ev.error(grid[q,t]['T_target_source'],T)) else 'wrong'

    cohorts = defaultdict(list)
    if isolated:
        for (i,j),traces in blind:
            a,b = [truth[frames[k]['id']]['room'] for k in (i,j)]
            cohorts['contact' if a==b else 'absent'].append(('all',traces))
        return dict(n_frames=len(frames),visit_pairs=len(groups),seeds=count,seed0=seed0,scale=scale,
                    assets=bank['digest'],checks=len(grid),sealed=receipt.hexdigest(),
                    results={k:summarize(v,{'all':judge}) for k,v in cohorts.items()})
    # A missing visit on an unrelated rover leaves a two-owner input
    # unchanged. Count those presentations once as an additional control.
    retained = dict(groups)
    unique_inputs = set()
    for (k,link),traces in blind:
        shape,kept,_,_ = cuts[k]
        cohort = shape if shape in ('full','negative') else 'sparse'
        cohorts[cohort].append(('all',traces))
        if cohort=='sparse':
            cohorts['contact' if link in kept else 'absent'].append(('all',traces))
    for seed in range(count):
        begin = seed*len(groups)
        for key,traces in blind[begin:begin+len(groups)]:
            k,link = key
            shape,kept,_,_ = cuts[k]
            token = seed,retained[key]
            if shape in ('full','negative') or token in unique_inputs:
                continue
            unique_inputs.add(token)
            cohorts['unique'].append(('all',traces))
    return dict(n_frames=len(frames), cuts=len(cuts), seeds=count, seed0=seed0, scale=scale,
                assets=bank['digest'], checks=len(grid), sealed=receipt.hexdigest(),
                results={k:summarize(v,{'all':judge}) for k,v in cohorts.items()})


def twins(runtime):
    import challenge_twins as twin
    import dense_twins
    import s3e_replay as e9

    ev.policy()
    cohorts = defaultdict(list)
    grades, receipts = {},{}

    def replay(name, views, reference, cache):
        frames,_ = e9.survey(views)
        ids = [f['id'] for f in frames]

        def fit(p):
            q,t = p
            k = ids[q],ids[t]
            if k not in cache:
                cache[k] = ev.geometry.verify_rgbd(frames[q],frames[t],**ev.VERIFY)
            return cache[k]

        bank = prepare(frames,{},fit)
        with ev.worker_settings(len(frames)):
            survey = Survey(frames,bank)
            decision = decide(survey,[(name,tuple(range(len(frames))))],ARMS+MEMORY+('strict_memory',))
        grid = dict(bank['fits'])
        cohorts[name.split('_')[-1]].extend(decision)
        receipts[name] = dict(raw=len(views),used=len(frames),checks=len(grid),visits=len(survey.dir.members),
                              assets=bank['digest'],sealed=hashlib.sha256(encode(decision)).hexdigest())

        def judge(p):
            return twin.grade(reference,ids[p[0]],ids[p[1]],grid[p])
        grades[name] = judge
        print(name,len(frames),'sealed',flush=True)

    for drive in twin.RUNS:
        evidence = runtime/'archived-recordings'/('benchmark-'+drive)/'evidence'
        all_frames,windows,ref = twin._load(runtime/drive,evidence)
        cache = {}
        for label,views in twin._slices(all_frames,windows):
            replay('twin_'+drive.split('-')[-1]+'_'+label, views, ref, cache)
        del all_frames,views,cache,ref
    for name,views,_,ref in dense_twins.cases(runtime):
        replay(name,views,ref,{})
    return dict(receipts=receipts,
                results={k:summarize(v,grades) for k,v in cohorts.items()})


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('kind',choices=('terminal','twins','isolated'))
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--seeds',type=int,default=10)
    parser.add_argument('--seed0',type=int,default=0)
    parser.add_argument('--scale',type=int,default=1)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    cv2.setNumThreads(1)
    result = (terminal(args.folder,args.seeds,args.seed0,args.scale,args.kind=='isolated')
              if args.kind!='twins' else twins(args.folder))
    with args.out.open('x') as stream:
        json.dump(result,stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')
    for key,rows in result['results'].items():
        print(key,rows[0]['count'])
        for row in rows:
            print(row['mib'],[(name,r['correct'],r['wrong'],r['unknown'],
                              round(r['bytes']/MIB/row['count'],3)) for name,r in row['metrics'].items()])


if __name__=='__main__':
    run()

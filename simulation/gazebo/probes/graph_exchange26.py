"""E26: causal cached request selection. Prediction only; no reference inputs."""
import argparse
from collections import Counter, defaultdict
from itertools import groupby
import json
from pathlib import Path
import resource
import time

import cv2
import numpy as np
from scipy.sparse import csr_matrix

from full_data import file_hash, write
from graph_current25 import current
from graph_corners20 import reciprocal
from graph_match25 import bank, fit_pairs, load_runs, requests
from graph_packets26 import make_packets, packet
from graph_search25 import search
from graph_stream25 import CHANNELS, proofs, replay
from paired_prepare import ORDER


RATES = (64, 128, 256, 512, None)  # KiB credited per released peer centre


def scores(directory):
    """Independent binary word cosines. No weighting by archive frequencies."""
    keys = list(directory)
    words = [directory[k]['words'] for k in keys]
    count = np.array([len(w) for w in words])
    matrix = csr_matrix((np.ones(count.sum(), np.float64), np.concatenate(words),
                        np.r_[0,count.cumsum()]), shape=(len(words),4<<16))
    dot = (matrix @ matrix.T).toarray()
    sim = dot / np.sqrt(np.maximum(1, count[:,None]*count[None,:]))
    return {k:dict(zip(keys,row)) for k,row in zip(keys,sim)}


class Link:
    """One subscriber and one independent publisher. All charges are per recipient."""
    def __init__(self, rate):
        self.rate = rate
        self.left = 0
        self.paid = Counter()
        self.have = set()
        self.catalog = []
        self.priors = []
        self.cache_hits = 0

    def send(self, kind, n):
        if self.rate:
            if n > self.left:
                raise ValueError('Unpaid packet')
            self.left -= n
        self.paid[kind] += n

    def reveal(self, key, costs, rich=False, roman=False, geometry=False):
        if self.rate:
            self.left += 1024*self.rate
        base = ('summary','layout') if geometry else ('summary',)
        for kind in (('summary','layout','context') if rich else base):
            self.send(kind, costs[kind])
            self.have.add((key,kind))
        if roman:
            self.send('summary', 4)  # additional uint32 solver response length
        self.catalog.append(key)

    def cost(self, key, kinds, costs):
        needed = [s for s in kinds if (key,s) not in self.have]
        if not needed:
            return 0
        return sum(costs[s] for s in needed) + len(packet(key, '+'.join(needed)))

    def fetch(self, key, kinds, costs):
        if key not in self.catalog:
            raise ValueError('Unreleased evidence')
        n = self.cost(key,kinds,costs)
        if self.rate and n > self.left:
            return False
        if n == 0:
            self.cache_hits += 1
            return True
        for s in kinds:
            if (key,s) not in self.have:
                self.send(s, costs[s])
                n -= costs[s]
                self.have.add((key,s))
        self.send('request',n)
        return True


def forecast(link, q, catalog, directory, *, layout=True):
    """Previous T estimates are hypotheses, never new measurements.
    Predict relative offsets at the current query in each peer placement.
    Prefer a test where predictions disagree and observable landmarks
    distinguish them. Null (no overlap) competes even with one placement.
    """
    now = directory[q]
    xy = np.array([directory[k]['level'][:2,3] for k in catalog])
    benefit = np.zeros(len(catalog))
    rivals = []
    for a,b,T in reversed(link.priors):
        if a == q:
            continue
        placement = directory[a]['level'] @ T @ np.linalg.inv(directory[b]['level'])
        pred = np.linalg.inv(placement) @ now['level']
        if any(np.linalg.norm(pred[:2,3]-old[:2,3]) < 2 and
               np.trace(old[:2,:2].T @ pred[:2,:2]) > 1.95 for old in rivals):
            continue
        rivals.append(pred)
        if len(rivals) == 3:
            break
    if not rivals:
        return benefit, False
    predictions = []
    for pred in rivals:
        delta = np.linalg.norm(xy-pred[:2,3], axis=1)
        prob = np.maximum(0.,1.-delta/10.)
        for i in np.flatnonzero(prob) if layout else ():
            target = directory[catalog[i]]
            x, y = now['nodes'], target['nodes']
            if min(len(x), len(y)) == 0:
                continue
            P = np.linalg.inv(pred) @ target['level']
            loc = y[:,:2] @ P[:2,:2].T + P[:2,3]
            error = np.linalg.norm(x[:,None,:2]-loc, axis=2)
            w,h = abs(x[:,None,3:]-y[:,3:]).transpose(2,0,1)
            agree = (w < .22) & (h < .45) & (error < 1.)
            evidence = agree * now['confidence'][:,None] * target['confidence']
            prob[i] *= 1 + min(1.,evidence.max(1).sum()/3)
        predictions.append(prob)
    # With one proposal test overlap vs no overlap. With several, also
    # value the difference between expected neighbourhoods, per byte.
    benefit = np.max(predictions,axis=0)
    if len(predictions)>1:
        benefit += np.ptp(predictions,axis=0)
    return benefit, len(rivals)>1


KINDS = ('gray','layout','texture')
JOINT = ('joint','four','backup','witness','bridge')


def verify_background(a, b, hypothesis):
    """Test the object pose as-is, using only texture outside upright footprints.
    Credit *all* backing captures so a second proof cannot reuse them.
    """
    if hypothesis is None:
        return None
    T = np.asarray(hypothesis['T'])
    match = reciprocal(a['desc'],b['desc'])
    x,y = match[:,:2].astype(int).T
    moved = b['xyz'][y] @ T[:3,:3].T + T[:3,3]
    keep = np.linalg.norm(a['xyz'][x]-moved,axis=1) <= .4
    if keep.sum() < 4:
        return None
    support = []
    for data, ids, old in zip((a,b),(x,y),hypothesis['support'],strict=True):
        pts = data['xyz'][ids[keep],:2]
        # A long baseline, not four pixels on one conveniently matching patch.
        if np.max(np.linalg.norm(pts[:,None]-pts,axis=2)) < 4.:
            return None
        support.append(sorted(set(old).union(map(int,data['index'][ids[keep]]))))
    return dict(hypothesis,support=support)


def choose(mode, link, q, fixed, directory, similarities):
    if mode not in ('active','sketch','cost','motion','reserve','light','extend'):
        return fixed, False
    # Two slots as in E25. Compare the same top-2 DINO pool to an
    # alternative selected over all currently visible scene summaries.
    catalog = link.catalog
    benefit, rivals = (forecast(link,q,catalog,directory,layout=mode!='motion')
                       if mode in ('active','motion','reserve','light','extend')
                       else (np.zeros(len(catalog)),False))
    # Exploratory: don't sacrifice the second discovery slot to a sketch
    # without a previous placement predicting overlap at the new centre.
    if mode in ('reserve','light','extend') and not np.any(benefit):
        return fixed, rivals
    def utility(i):
        k = catalog[i]
        n = link.cost(k,KINDS,directory[k]['cost'])
        if mode in ('reserve','light','extend'):
            value = benefit[i] * (similarities[q][k] if mode=='reserve' else 1)
        else:
            value = (1 + benefit[i]) * similarities[q][k]
        # Floor avoids cache monopolies, caps price advantage at 2x.
        cost = max(65536,min(131072,n)) if mode != 'sketch' else 1
        return value/cost
    order = sorted(range(len(catalog)), key=lambda i:(-utility(i),catalog[i]))
    if not order:
        return [], False
    best = catalog[order[0]]
    if mode=='extend':
        return fixed+[best] if best not in fixed else fixed, rivals
    if mode in ('reserve','light'):
        return (fixed if best in fixed else fixed[:1]+[best]), rivals
    return ([best]+[k for k in fixed if k!=best])[:2], rivals


def schedule(events, shortlist, directory, similarities, solve, mode, rate, confirmed=None):
    """Simulated synchronous local verification. solve() only sees paid pairs."""
    rich = mode in ('sketch','cost','active','motion','reserve')
    channels, kinds = {
        'image': (('rgbd',), ('gray','rgbd')),
        'frozen': (CHANNELS, KINDS+('rgbd',)),
        'roman': (('roman',), ('gray','roman')),
        'texture': (('texture',), ('gray','texture')),
    }.get(mode, (('texture','local','graph'), KINDS))
    if mode in JOINT:
        channels, kinds = ('texture','local','roman'), KINDS+('roman',)
    links = defaultdict(lambda:Link(rate))
    bridged, history = set(), defaultdict(list)
    rows, trace = [], []
    counters = Counter()
    for clock,group in groupby(events, key=lambda x:x[0]):
        now = list(group)
        for _, name, k in now:
            for n in ORDER:
                if n != name:
                    links[n,name].reveal(k,directory[k]['cost'],rich,
                                         mode=='roman' or mode in JOINT,mode in ('light','extend'))
        for _,name,q in now:
            for peer in ORDER:
                if name == peer:
                    continue
                link = links[name,peer]
                fixed = shortlist.get((q,peer),[])
                chosen, rivals = choose(mode,link,q,fixed,directory,similarities)
                counters['competing'] += int(rivals)
                lane = name,peer
                cheap = mode=='bridge' and lane in bridged
                pending = []
                for k in chosen:
                    counters['attempts'] += 1
                    if not link.fetch(k,KINDS if cheap else kinds,directory[k]['cost']):
                        counters['blocked'] += 1
                        continue
                    counters['beyond'] += int(k not in fixed)
                    pending.append(k)
                trace.append([clock,q,peer,pending,link.left])
                for k in pending:
                    r = solve(q,k,mode)
                    row = dict(keys=[q,k], **{c:None for c in CHANNELS})
                    for channel in channels:
                        if cheap and channel=='roman':
                            continue
                        # Reuse E25's generic disjoint support test for ROMAN.
                        row['graph' if channel=='roman' else channel] = r[channel]
                    if mode == 'texture' and row['texture'] and row['texture']['count'] < 8:
                        row['texture'] = None
                    if mode=='four' and row['graph'] and row['graph']['count'] < 4:
                        row['graph'] = None
                    if mode=='backup' and (row['texture'] or row['local']):
                        row['graph'] = None
                    if mode in ('active','motion','reserve','light','extend'):
                        for ch in ('texture','local','graph'):
                            if row[ch] and np.linalg.norm(np.asarray(row[ch]['T'])[:2,3]) <= 10.:
                                link.priors.append((q,k,np.asarray(row[ch]['T'])))
                    rows.append(row)
                    if mode=='bridge' and not cheap and any(row[c] for c in CHANNELS):
                        history[lane].append(row)
                if mode=='bridge' and not cheap and pending and confirmed(history[lane]):
                    # Preserve existing factors. After a first direct proof
                    # stop buying semantic fits, but continue local checks.
                    bridged.add(lane)
    paid = sum((l.paid for l in links.values()),Counter())
    return rows,trace,dict(counters,bytes=sum(paid.values()),packets=dict(paid),
                           hits=sum(l.cache_hits for l in links.values()),
                           max_lane=max(sum(l.paid.values()) for l in links.values()))


def run(job, out, roman=None, modes=None, reuse=None):
    start = time.monotonic()
    cv2.setNumThreads(1)
    runs, corrected = load_runs(job,False,True)
    _, frames = load_runs(job,True,True)
    source = job/'received'
    baseline = json.loads((source/'raw-frozen.json').read_bytes())
    inputs = {n:file_hash(source/n) for n in ('blind.json','raw-frozen.json','raw.json','rgbd.json')}
    if (baseline['order'] != inputs['blind.json'] or baseline['fit_hash'] != inputs['raw.json']
            or baseline['rgbd_hash'] != inputs['rgbd.json'] or not baseline['raw']):
        raise ValueError('Different source predictions')
    events = sorted((c['elapsed_ns'],c['name'],k) for k,c in frames.items())
    pairs = list(requests(job,frames,received=True))
    cache = {tuple(r['keys']):r for r in baseline['rows']}
    if list(cache)!=pairs:
        raise ValueError('Pair mismatch')
    blind = json.loads((source/'blind.json').read_bytes())
    if file_hash(job/'results/dino.npz') != blind['dino_sha256']:
        raise ValueError('Different DINO')
    with np.load(job/'results/dino.npz',allow_pickle=False) as dino:
        if search(events,dict(dino))['requests'] != blind['requests']:
            raise ValueError('Not the E25 schedule')
    short = defaultdict(list)
    for q,k in pairs:
        short[q,frames[k]['name']].append(k)
    inputs.update(lib=file_hash(job/'edges.dylib'),dino=blind['dino_sha256'])
    if inputs['lib'] != json.loads((source/'raw.json').read_bytes())['library']:
        raise ValueError('Different graph solver')
    parts = bank(job,True,frames)
    if reuse:
        # Optional acceleration only. Reuse deterministic pair functions,
        # never decisions, row order, costs, aggregates or ground truth.
        sealed = json.loads((reuse/'seal.json').read_bytes())
        if inputs != sealed['inputs']:
            raise ValueError('Different source cache')
        inputs['reuse'] = file_hash(reuse/'seal.json')
        for name,digest in sealed['hashes'].items():
            if not name.startswith(('active-', 'cost-', 'sketch-')):
                continue
            src = reuse/(name+'.json')
            if file_hash(src)!=digest:
                raise ValueError('Changed pair function cache')
            for row in json.loads(src.read_bytes())['rows']:
                cache.setdefault(tuple(row['keys']),row)
    directory, views, index = make_packets(job,frames,parts)
    similarities = scores(directory)
    out.mkdir(exist_ok=False)
    print('Packet bank ready',len(events),'in',round(time.monotonic()-start,2),'s',flush=True)
    timing = dict(setup=time.monotonic()-start)
    extras = {}

    tested = {}
    def solve(q,k,mode):
        if (q,k) not in cache:
            if mode not in ('active','sketch','cost','motion','reserve','light','extend','third'):
                raise ValueError('Unexpected off-schedule request')
            v = fit_pairs(parts,[(q,k)],job/'edges.dylib',1)[0]
            cache[q,k] = v
            extras[q,k] = v
        if mode=='witness':
            if (q,k) not in tested:
                tested[q,k] = verify_background(parts[q]['near'],parts[k]['near'],cache[q,k]['roman'])
            return dict(cache[q,k],roman=tested[q,k])
        return cache[q,k]

    def confirmed(history):
        return bool(proofs(history,frames,views))

    romans = {'roman':'', 'roman_near':'near-', 'roman_shape':'shape-'}
    defaults = list(romans)+list(JOINT) if roman else [
        'frozen','image','texture','window','sketch','cost','active','motion','reserve','light','extend','third']
    for arm in modes or defaults:
        if arm not in defaults:
            raise ValueError('Unrecognized arm: '+arm)
        mode = 'roman' if arm in romans else arm
        candidates = short
        if mode=='third':
            by_owner = defaultdict(lambda: type(index)())
            candidates = {}
            for clock, group in groupby(events, key=lambda x:x[0]):
                batch = list(group)
                for _, owner, k in batch:
                    by_owner[owner].add_encoded(index.encode(k))
                for _, owner, q in batch:
                    for peer in ORDER:
                        if peer==owner:
                            continue
                        ranked = [k for k,_ in by_owner[owner].rank(q,by_owner[peer],'global')[:3]]
                        if ranked[:2]!=short.get((q,peer),[]):
                            raise ValueError('Different DINO ranks')
                        candidates[q,peer] = ranked
        if roman:
            prefix = romans.get(arm,'')
            for n in ('wire.json','rows.json'):
                inputs[prefix+n] = file_hash(roman/(prefix+n))
            lengths = json.loads((roman/(prefix+'wire.json')).read_bytes())
            if set(lengths)!=set(frames):
                raise ValueError('Incomplete ROMAN inventory')
            for k,size in lengths.items():
                directory[k]['cost']['roman'] = int(size)
            predictions = json.loads((roman/(prefix+'rows.json')).read_bytes())
            if [tuple(r['keys']) for r in predictions]!=pairs:
                raise ValueError('ROMAN schedule mismatch')
            for pair,r in zip(pairs,predictions):
                cache[pair]['roman'] = r['roman']
        for rate in RATES:
            before = time.monotonic()
            key = arm+'-'+str(rate or 'open')
            rows,trace,cost = schedule(events,candidates,directory,similarities,solve,mode,rate,confirmed)
            decisions = proofs(rows,frames,views)
            if mode=='frozen' and not rate and (rows!=baseline['rows'] or
                    json.loads(json.dumps(decisions))!=baseline['events']):
                raise ValueError('Unmetered run failed to reproduce E25')
            pred = replay(rows,decisions,corrected)
            pred['current'] = current(runs,corrected,pred['samples'])
            write(out/(key+'.json'),dict(pred,mode=arm,rate=rate,rows=rows,trace=trace,cost=cost))
            timing[key] = time.monotonic()-before
            print(key,len(rows),len(decisions),cost['bytes'],round(timing[key],2),flush=True)

            if mode in ('active','motion','reserve','light','extend','bridge'):
                # Physically remove gallery suffix, old rows and hypotheses
                # are not supplied to the scheduler. No unrequested extra fits.
                for part in (1,2,3):
                    cut = events[len(events)*part//4][0]
                    pre = [e for e in events if e[0]<=cut]
                    d = {k:directory[k] for _,_,k in pre}
                    sub = {l:v for l,v in short.items() if l[0] in d}
                    a,b,_ = schedule(pre,sub,d,scores(d),solve,mode,rate,confirmed)
                    if b!=[t for t in trace if t[0]<=cut] or proofs(a,frames,views)!=[
                            e for e in decisions if e['at']<=cut]:
                        raise ValueError('Suffix-dependent request or decision')
    write(out/'seal.json',dict(inputs=inputs,extra=len(extras),timing=timing,
        rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        hashes={p.stem:file_hash(p) for p in sorted(out.glob('*.json'))}))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('job',type=Path)
    cli.add_argument('out',type=Path)
    cli.add_argument('--roman',type=Path)
    cli.add_argument('--reuse',type=Path)
    cli.add_argument('--modes',nargs='+')
    run(**vars(cli.parse_args()))

"""Bound full-image requests per rover, not per peer. Frozen guards.

A 10-second bucket of local queries closes at its time boundary, after
all shortlist replies for its own queries arrive. Only local pictures and
earlier peer nominations enter bids. Context always respects original
receipt, not the later delivery time. No world poses or geometric outcomes
are used in bidding. Shared-wire FIFO, not a radio measurement.
"""
import argparse
from collections import defaultdict
from functools import partial
from itertools import combinations
import json
from pathlib import Path

import cv2

from benchmark_alignment import Trial
from terminal_eval import CONFIG, CACHE, read_grid, promote, sha
import terminal_data
from terminal_wire import Exchange, RATES, barrier, encode, judge, queries, verify_split

BUCKET_S = 10


def select(rows, reserved, distinct, budget, reuse):
    """Reuse previously acquired images; buy at most budget more.

    For a shared image, rank on the weaker score of its strongest pair
    with distinct local views. The control bids its single highest score.
    """
    targets = defaultdict(list)
    for q,t,score in rows:
        targets[t].append((q,score))
    bids = []
    for t,entries in targets.items():
        if t in reserved:
            continue
        if reuse:
            support = [min(x,y) for (a,x),(b,y) in combinations(entries,2) if distinct(a,b)]
            if not support:
                continue
            priority = max(support)
        else:
            priority = max(s for q,s in entries)
        bids.append((-priority,t))
    chosen = reserved.union(k for _,k in sorted(bids)[:budget])
    return [(q,t) for q,t,_ in rows if t in chosen]


class Window(Exchange):
    def play(self, schedule, distinct, budget, reuse):
        windows = defaultdict(list)
        reserved = defaultdict(set)
        for obs in schedule:
            stamp,a = obs[:2]
            if obs[4]:
                windows[int(stamp//BUCKET_S),a].append(obs)

        def release(key,when):
            _,a = key
            rows = [(q,t,score) for _,_,q,_,choices,*_ in windows[key]
                    for ranked in choices.values() for t,score in ranked]
            for q,t in select(rows,reserved[a],distinct,budget,reuse):
                reserved[a].add(t)
                self.expect.add((q,t))
                self.request(when,a,t,'image',partial(self.verified,(q,t)))

        pending = []
        for key,bucket in sorted(windows.items()):
            # One timer and one response per earlier peer per query.
            done = barrier(1+sum(len(obs[4]) for obs in bucket),partial(release,key))
            pending.append(((key[0]+1)*BUCKET_S,done))
            for stamp,a,q,length,choices,*_ in bucket:
                for peer,candidates in choices.items():
                    reply = partial(self.radio.send,sender=peer,kind='choices',key=q,
                                    size=len(encode(candidates)),done=done)
                    pending.append((stamp,partial(self.radio.send,sender=a,kind='query',
                                                  key=q,size=length+8,done=reply)))
        for when,callback in sorted(pending,key=lambda r:r[0]):
            self.radio.advance(when)
            callback(when)
        row = self.run([])
        row['images'] = sum(map(len,reserved.values()))
        return row


def replay(frames, grid, veto, plans, sizes):
    data = {f['id']:dict(f) for f in frames}
    check = Trial(CONFIG,'global',{})
    for frame in data.values():
        check._cache_features(frame)

    def distinct(a,b):
        return check._distinct_views(data[a],data[b])

    rovers = sorted({f['robot_id'] for f in frames})
    rows = []
    for n in range(2,len(rovers)+1):
        bank = [f for f in frames if f['robot_id'] in rovers[:n]]
        schedule = queries(bank)
        for rate in RATES:
            for budget in (1,2):
                for reuse in (False,True):
                    arm = Window(bank,'split',rate,veto,plans,sizes)
                    stats = arm.play(schedule,distinct,budget,reuse)
                    lanes = defaultdict(list)
                    for q,t in arm.checks:
                        lanes[arm.owner[q],arm.owner[t]].append((q,t))
                    events = []
                    for lane,pairs in lanes.items():
                        src = [dict(f) for f in bank if f['robot_id'] in lane]
                        after = {p:dict(grid[p],ok=False,reason='withheld')
                                 if veto.get(p,{}).get('union') else grid[p] for p in pairs}
                        event = promote(src,after,pairs)
                        if event:
                            index,active = event
                            events.append(dict(lane=lane,time_s=arm.checks[pairs[index-1]],active=active))
                    eligible = {p:t for p,t in arm.checks.items() if p in veto and not veto[p]['union']}
                    rows.append(dict(stats,n=n,bps=rate,mode='reuse' if reuse else 'best',
                                     budget=budget,guard='union',events=events,eligible=eligible))
    return rows


def run(folder,out):
    if out.exists():
        raise FileExistsError(out)

    def sources():
        names = ('terminal_wire.py','terminal_data.py','terminal_eval.py')
        paths = [Path(__file__),*(Path(__file__).with_name(k) for k in names),folder/CACHE,folder/'truth.json']
        return {p.name:sha(p) for p in paths}

    before = sources()
    frames = terminal_data.load(folder)
    grid = read_grid(folder,frames)
    veto,plans,sizes = verify_split(frames,grid)
    rows = replay(frames,grid,veto,plans,sizes)
    results = judge(rows,frames,grid,terminal_data.truth(folder,frames))
    if sources()!=before:
        raise ValueError('Inputs changed')
    with out.open('x') as stream:
        json.dump(dict(scope=__doc__,hashes=before,window_s=BUCKET_S,results=results),
                  stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))

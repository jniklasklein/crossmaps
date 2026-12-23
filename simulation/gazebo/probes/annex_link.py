"""One-way annex revisit: charge the summary bank, then requests and cached RGB-D.

This is NOT the two-way discovery protocol. Query arrivals start at t=0; a
cold receiver must pay for its entire prior library first. Isolate bandwidth
by replaying frozen decisions at every rate; only then join verifier labels.
"""
import argparse
import json
from pathlib import Path

from alignment_pairs import APP, sha
from collab_retrieval_exchange import _Radio, _RESULT

RATES = (100_000, 500_000, 1_000_000)
DEADLINES = (30, 120, 300)


class Endpoint:
    def __init__(self, source_id, link):
        self.source_id = source_id
        self.link = link

    def receive(self, now, kind, sender, key, payload):
        if kind == 'request':
            self.link.send(now,self,'evidence',key)
        elif kind == 'evidence':
            self.link.complete(now,key)
        elif kind == 'bank':
            self.link.ready = True
            for q in self.link.waiting:
                self.link.request(now,q)
            self.link.waiting.clear()


class Revisit:
    def __init__(self, rate, sizes):
        self.radio = _Radio(rate,[],None,None)
        self.sizes = sizes
        self.a = Endpoint('rover_a:annex',self)
        self.b = Endpoint('rover_b:annex',self)
        self.cache = set()
        self.pending = {}
        self.ready = False
        self.waiting = []
        self.checks = []

    def send(self, now, sender, kind, key):
        other = self.b if sender is self.a else self.a
        size = self.sizes[key] if kind=='evidence' else _RESULT.size if kind=='report' else 0
        self.radio.send(now,sender.source_id,other,kind,key,bytes(size))

    def check(self, now, q, key):
        self.checks.append((now,q,key))
        self.send(now,self.a,'report',[q,key])

    def complete(self, now, key):
        self.cache.add(key)
        for q in self.pending.pop(key):
            self.check(now,q,key)

    def request(self, now, q):
        for key in self.top[q]:
            if key in self.cache:
                self.check(now,q,key)
            else:
                if key not in self.pending:
                    self.pending[key] = []
                    self.send(now,self.a,'request',key)
                self.pending[key].append(q)

    def replay(self, arm, cold):
        self.top = arm['top2']
        if cold:
            self.radio.send(0.,self.b.source_id,self.a,'bank','all',bytes(arm['summary_bytes']))
        else:
            self.ready = True
        for i,q in enumerate(self.top):
            now = 2.*i
            self.radio.advance(now)
            if self.ready:
                self.request(now,q)
            else:
                self.waiting.append(q)
        self.radio.advance(float('inf'))
        jobs = {(q,t) for q,keys in self.top.items() for t in keys}
        if (len(jobs)!=len(self.checks) or jobs!={(q,t) for _,q,t in self.checks}
                or sum(self.sizes[t] for t in self.cache)!=arm['top2_evidence_bytes']):
            raise ValueError('Check or transfer mismatch')
        return self.checks

def experiment(report):
    rows = []
    for trial in report['results']:
        for name,arm in trial['arms'].items():
            for cold in (True,False):
                for bps in RATES:
                    run = Revisit(bps,report['evidence_bytes'])
                    checks = run.replay(arm,cold)
                    good, bad = {}, []
                    for when,q,t in checks:
                        result = report['checks'][q][t]
                        if result['correct']:
                            good.setdefault(q,when)
                        elif result['ok']:
                            bad.append(when)
                    if len(good)!=arm['hits']['2'] or len(bad)!=arm['false_checks']:
                        raise ValueError('Mismatched opportunity score')
                    rows.append(dict(bank=trial['name'], method=name, cold=cold, bps=bps,
                        bytes=run.radio.wire, packet_bytes=dict(run.radio.by_kind),
                        finished_s=round(run.radio.free,3),
                        first_correct_s=round(min(good.values()),3) if good else None,
                        hits={str(d):sum(t<=d for t in good.values()) for d in DEADLINES},
                        wrong_fits={str(d):sum(t<=d for t in bad) for d in DEADLINES}))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('scores',type=Path)
    parser.add_argument('out',type=Path)
    args = parser.parse_args()
    report = json.loads(args.scores.read_bytes())
    # JSON object insertion order in the score file is query order. Require
    # the same traversal across all arms; keep the original file order.
    orders = {tuple(arm['top2']) for row in report['results'] for arm in row['arms'].values()}
    if len(orders)!=1 or len(next(iter(orders)))!=report['queries']:
        raise ValueError('Inconsistent query order')
    result = dict(input_sha256=sha(args.scores), source=sha(Path(__file__)),
                  radio=sha(APP/'collab_retrieval_exchange.py'), query_interval_s=2,
                  eligible=report['eligible'], scope=__doc__, results=experiment(report))
    with args.out.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')

"""One-way annex revisit, archive-side search instead of copying B's bank.

A sends causal query descriptors, B ranks them on arrival and returns IDs.
A then explicitly requests missing RGB-D as in the cold bank treatment. No
label or expected-rank access in either endpoint. Evidence and reports are
charged at their serialized sizes; use frozen verifier decisions afterward.
"""
import argparse
import json
from pathlib import Path
import struct

from annex_link import Revisit, Endpoint, RATES, DEADLINES
from annex_score import (Library, ObjectIndex, DualShortlist, Shortlist, _GlobalIndex,
                         _encode, cohorts, load, receipt, sha, LIMIT, APP)


def encode(frame, mode):
    if mode == 'graph':
        return _encode(frame)
    image = _GlobalIndex()
    image.add(frame)
    raw = image.encode(frame['id'])
    if mode == 'global':
        return raw
    return struct.pack('!I', len(raw)) + raw + _encode(frame)


class Archive(Endpoint):
    def __init__(self, link, mode, bank):
        super().__init__('rover_b:annex', link)
        self.mode = mode
        self.bank = bank
        self.index = {'global': _GlobalIndex, 'cascade': Shortlist,
                      'graph': ObjectIndex, 'dual': DualShortlist}[mode]()
        self.seen = set()

    def receive(self, now, kind, sender, key, payload):
        if kind != 'query':
            return super().receive(now,kind,sender,key,payload)
        if key in self.seen:
            raise ValueError('Repeated query')
        self.seen.add(key)
        if self.mode == 'global':
            received = self.index.add_encoded(payload)
            rows = self.index.rank(received, self.bank, 'global')
        elif self.mode == 'graph':
            received = self.index.add_encoded(payload)
            rows = self.index.rank(received, self.bank, 'graph')
        else:
            cut = 4 + struct.unpack_from('!I', payload)[0]
            received = self.index.add_encoded(payload[4:cut], payload[cut:])
            rows = self.index.rank(received, self.bank, limit=LIMIT)
        if received != key:
            raise ValueError('Mislabeled query')
        self.link.radio.send(now,self.source_id,self.link.a,'choices',key,
                             json.dumps([t for t,_ in rows[:2]],separators=(',',':')).encode())


class Client(Endpoint):
    def receive(self, now, kind, sender, key, payload):
        if kind != 'choices':
            return super().receive(now,kind,sender,key,payload)
        self.link.top[key] = json.loads(payload)
        self.link.request(now,key)


class Remote(Revisit):
    def __init__(self, rate, sizes, mode, bank):
        super().__init__(rate, sizes)
        self.a = Client('rover_a:annex',self)
        self.b = Archive(self,mode,bank)
        self.top = {}

    def search(self, queries):
        for i, frame in enumerate(queries):
            now = 2.*i
            self.radio.advance(now)
            self.radio.send(now,self.a.source_id,self.b,'query',frame['id'],encode(frame,self.b.mode))
        self.radio.advance(float('inf'))
        return self.checks


def grade_delivery(run, arm, grid):
    if list(run.top.items()) != list(arm['top2'].items()):
        raise ValueError('Remote rank or order differed')
    jobs = [(q,t) for q,keys in run.top.items() for t in keys]
    if (sorted(jobs) != sorted((q,t) for _,q,t in run.checks)
            or sum(run.sizes[t] for t in run.cache) != arm['top2_evidence_bytes']):
        raise ValueError('Remote transfer mismatch')
    good, bad = {}, []
    for when,q,t in run.checks:
        result = grid[q][t]
        if result['correct']:
            good.setdefault(q,when)
        elif result['ok']:
            bad.append(when)
    if len(good)!=arm['hits']['2'] or len(bad)!=arm['false_checks']:
        raise ValueError('Mismatched opportunity score')
    return dict(bytes=run.radio.wire, packet_bytes=dict(run.radio.by_kind),
                finished_s=round(run.radio.free,3),
                first_correct_s=round(min(good.values()),3) if good else None,
                hits={str(d):sum(t<=d for t in good.values()) for d in DEADLINES},
                wrong_fits={str(d):sum(t<=d for t in bad) for d in DEADLINES})


def experiment(queries, peers, labels, report):
    trials = {row['name']:row for row in report['results']}
    rows = []
    for name, frames in cohorts(peers,labels):
        library, images = Library(), _GlobalIndex()
        for f in frames:
            library.add(f)
            images.add_encoded(encode(f,'global'))
        for method, arm in trials[name]['arms'].items():
            if library.digest.hexdigest()!=arm['library_digest']:
                raise ValueError('Changed bank')
            bank = images if method=='global' else getattr(library,method)
            for rate in RATES:
                run = Remote(rate,report['evidence_bytes'],method,bank)
                run.search(queries)
                rows.append(dict(bank=name,method=method,bps=rate,
                                 **grade_delivery(run,arm,report['checks'])))
    return rows


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs','features','truth','scores','out'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    data = args.inputs,args.features,args.truth
    report = json.loads(args.scores.read_bytes())
    if receipt(*data) != report['receipt']:
        raise ValueError('Inputs or scorer changed')
    rows = experiment(*load(*data), report)
    result = dict(input_sha256=sha(args.scores), source=sha(Path(__file__)),
                  link=sha(Path(__file__).with_name('annex_link.py')),
                  radio=sha(APP/'collab_retrieval_exchange.py'), query_interval_s=2,
                  eligible=report['eligible'], scope=__doc__, results=rows)
    with args.out.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write('\n')

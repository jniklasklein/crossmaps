"""E17 reference-side audit and scoring. Never called by any ranking or estimator."""
from collections import Counter
import argparse
from itertools import combinations, permutations
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np

from full_data import file_hash, write
from paired_cohort import make
from paired_metrics import grade, heading_bins, place_auc
from paired_objects import read_run
from paired_prepare import ORDER, dumps
import paired_score
from paired_score import centre_prediction
from summarize_paired import neighbours


def stats(rows):
    estimates = sum(r['m'] is not None for r in rows)
    correct = sum(r['ok'] for r in rows)
    return dict(correct=correct, returned=estimates, wrong=estimates-correct,
                missed=len(rows)-estimates, bins=heading_bins(rows),
                strict=sum(r['ok'] and r['m'] <= .1 for r in rows), rows=rows)


def archive(root):
    bank = {n: read_run(root,n) for n in ORDER}
    if len({r['local'] for r in bank.values()}) != 1:
        raise ValueError('Different odometry sources')
    return bank


class Evaluation:
    def __init__(self, root, labels, requests, pilot=False):
        self.cohort, self.known = make(root, labels, ORDER)
        if not pilot:
            bank = archive(root)
            if any('diagnostic' not in r for r in bank.values()):
                raise ValueError('Not a full-drive archive')
        else:
            bank = {name:read_run(root,name) for name in ORDER}
        self.inputs = {k:v['sha256'] for k,v in bank.items()}
        self.keys = [[c['key'] for c in r['centres']] for r in bank.values()]
        self.centres = {c['key']:c for r in bank.values() for c in r['centres']}
        self.pairs = [(i,j) for a,b in combinations(self.keys,2) for i in a for j in b]
        self.ids = [r['keys'] for r in self.cohort['selected']]
        if self.ids != json.loads(requests.read_bytes()):
            raise ValueError('Changed given-pair cohort')
        self.rows = {tuple(keys):i for i,keys in enumerate(self.pairs)}
        self.targets = neighbours(self.cohort)
        self.index = {k:i for i,k in enumerate(self.known)}
        self.routes = {k:idx for idx,row in enumerate(self.keys) for k in row}
        self.dist = np.full((len(self.known),len(self.known)),np.nan)
        for a,b in self.pairs:
            if a in self.known and b in self.known:
                i,j = self.index[a],self.index[b]
                self.dist[i,j] = self.dist[j,i] = np.linalg.norm(
                    self.known[a][:3,3] - self.known[b][:3,3])
        self.allowed = [(self.rows[i,j], self.index[i], self.index[j])
                        for i,j in self.pairs if i in self.known and j in self.known]

    def judge(self, a, b, pose, camera=False, oracle=False):
        truth = np.linalg.inv(self.known[a]) @ self.known[b]
        if camera:
            pose = centre_prediction(pose, self.centres[a]['level_camera'],
                                     self.centres[b]['level_camera'], truth if oracle else None)
        return dict(keys=[a,b], **grade(truth, pose))

    def objects(self, path, methods):
        with np.load(path,allow_pickle=False) as data:
            if (json.loads(data['inputs'].item()) != self.inputs or
                    list(map(tuple, data['keys'].tolist())) != self.pairs):
                raise ValueError('Mismatched sensor pair order')
            archives = json.loads(data['archives'].item())
            if set(archives) != set(ORDER) or not all(v>0 for v in archives.values()):
                raise ValueError('Missing archive cost')
            selected, x, y = np.array(self.allowed).T
            results, places = {}, {}
            for name in methods:
                fits, votes = data[name], data[name+'_n']
                if fits.shape != (len(self.pairs),4,4) or votes.shape != (len(self.pairs),):
                    raise ValueError('Invalid prediction array')
                valid = np.isfinite(fits).all(axis=(1,2))
                if (not np.isnan(fits[~valid]).all() or np.any(votes<0)
                        or not np.array_equal(votes>0, valid)
                        or not np.allclose(fits[valid,3], [0,0,0,1])):
                    raise ValueError('Invalid solver result')
                R = fits[valid,:3,:3]
                if not np.allclose(R.transpose(0,2,1)@R, np.eye(3),atol=1e-5) or np.any(np.linalg.det(R)<0):
                    raise ValueError('Invalid solver rotation')
                results[name] = stats([self.judge(a,b, fits[k] if valid[k] else None)
                                       for a,b in self.ids for k in [self.rows[a,b]]])
                counts = np.zeros_like(self.dist)
                counts[x,y] = counts[y,x] = votes[selected]
                far = np.triu(self.dist>=30.,1)
                places[name] = dict(**place_auc(self.dist, counts), far=int(far.sum()),
                                    far_outputs=int(np.count_nonzero(counts[far])))
        return results, places, archives

    def images(self, path):
        data = json.loads(path.read_bytes())
        # Table II supplies the images. Retain the rigid-transform and cost
        # checks from E16, but not the E15 communication limit.
        with patch.object(paired_score, 'CAP', float('inf')):
            paired_score.audit(data,self.cohort,set(map(tuple,self.ids)),
                               ('direct','sg_pnp','sg_direction'))
        if data['inputs']!=self.inputs or [r['keys'] for r in data['rows']]!=self.ids:
            raise ValueError('Images used inconsistent inputs or pairs')
        results = {}
        for name in ('direct','sg_pnp','sg_direction'):
            rows = [self.judge(*r['keys'], r['fits'][name]['T'], True, name=='sg_direction')
                    for r in data['rows']]
            results[name] = stats(rows)
        return results, Counter(r['reason'] for r in data['rows'])

    def discovery(self, data, registration):
        if data['inputs'] != self.inputs or set(data['hits']) != set(self.centres):
            raise ValueError('Mismatched semantic replay')
        actual = {name:{frozenset(r['keys']) for r in s['rows'] if r['ok']}
                  for name,s in registration.items() if name!='sg_direction'}
        metrics = {}
        for mode in ('global','segments','objects','graph','dual'):
            ranks = {}
            covered = dict.fromkeys(actual,0)
            for key, positive in self.targets.items():
                top = data['hits'][key][mode]
                if (len(top)>10 or len(set(top))!=len(top)
                        or any(self.routes[t]==self.routes[key] for t in top)):
                    raise ValueError('Bad or local retrieval')
                ranks[key] = next((i+1 for i,t in enumerate(top) if t in positive), 0)
                prefix = {frozenset([key,t]) for t in top[:5]}
                for name,pairs in actual.items():
                    covered[name] += bool(prefix & pairs)
            metrics[mode] = dict(hits=[sum(0<r<=k for r in ranks.values()) for k in (1,5,10)],
                                 correct_pose_in_first5=covered, ranks=ranks)
        return dict(queries=len(self.targets), scores=metrics, sizes=data['sizes'])

    def decisions(self, data):
        if [(e['query'],e['peer']) for e in data['links']] != list(permutations(ORDER,2)):
            raise ValueError('Missing directions')
        outcomes = {}
        for lane in data['links']:
            fits = {tuple(r['keys']):r for r in lane['verified']}
            for name, event in lane['events'].items():
                row = outcomes.setdefault(name,Counter())
                row['directions'] += 1
                checks = [tuple(k) for k in lane['order'][name.split('_')[0]]]
                if len(set(checks)) != len(checks):
                    raise ValueError('Repeated scheduled pair')
                context = name.endswith('_context')
                def admitted(pair):
                    return pair in fits and not (context and fits[pair]['veto'])
                def judge(pair):
                    q,t = pair
                    if q not in self.known or t not in self.known:
                        return None
                    return self.judge(t,q,fits[pair]['camera'],camera=True)['ok']
                row['checks'] += len(checks)
                for pair in filter(admitted, checks):
                    ok = judge(pair)
                    row['fit_unknown' if ok is None else 'fit_ok' if ok else 'fit_wrong'] += 1
                if event is None:
                    row['no_event'] += 1
                    continue
                i, active = event
                keys = [tuple(k) for k in active]
                if not keys or not all(k in checks[:i] and admitted(k) for k in keys):
                    raise ValueError('Unsupported first promotion')
                values = [judge(pair) for pair in keys]
                row['wrong' if False in values else 'unknown' if None in values else 'correct'] += 1
        return outcomes


def evaluate(root, labels, folder, out, pilot=False, native=False):
    ev = Evaluation(root, labels, folder/'pairs.json', pilot)
    registration, pr, costs = {}, {}, {}
    sources = ['pairs.json','blind.json','images.json']
    for bank, names in [('layout',('layout','pre_gate','clipper','gravity')),
                        ('semantic',('roman','roman_release'))] + (
                            [('native',('roman','roman_release'))] if native else []):
        file = bank+'.npz'
        poses, place, sizes = ev.objects(folder/file, names)
        prefix = bank+'_' if bank!='layout' else ''
        registration.update({prefix+k:v for k,v in poses.items()})
        pr.update({prefix+k:v for k,v in place.items()})
        sources.append(file)
        costs[bank] = sizes
    visual, reasons = ev.images(folder/'images.json')
    registration.update(visual)
    replay = json.loads((folder/'blind.json').read_bytes())
    summary = dict(pilot=pilot, hashes={f:file_hash(folder/f) for f in sources},
                   cohort=ev.cohort, registration=registration, place=pr, archives=costs,
                   ranking=ev.discovery(replay,registration), reasons=reasons,
                   decisions=ev.decisions(replay))
    write(out,summary)
    print('Eligible',len(ev.ids),'of',len(ev.pairs),'unknown',ev.cohort['unknown'])
    for k,r in registration.items():
        print(k,r['correct'],r['wrong'],r['missed'],r['bins']['macro'],r['strict'])
    for k,r in summary['ranking']['scores'].items():
        print(k,r['hits'])
    print(dumps(summary['decisions']))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('root','labels','folder','out'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--pilot', action='store_true')
    cli.add_argument('--native', action='store_true')
    evaluate(**vars(cli.parse_args()))

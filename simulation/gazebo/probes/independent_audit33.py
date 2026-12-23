"""E33: compare part discovery on the exact E32 fixed G camera placements.

Predict with neither labels nor reference poses. Reproduce J and O first.
I and N may differ in parent budgets, not in discoveries or affinity.
Seal all predictions before judging their union with E31's surface audit.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np

import collab_independent33 as matcher
import consolidation_audit32 as base
import part_audit31 as old


BASE = '76a7b8e7ac64c118b35595ae838abcc9896926a66fbcd9740739df186b0b6c19'
ARMS = 'JOIN'
CONTRASTS = ('JO', 'JI', 'ON', 'JN', 'IN')


def sources():
    files = [Path(matcher.__file__), Path(__file__)]
    return dict(base.sources(), **{p.name:old.sim.sha(p) for p in files})


def inputs(args, name):
    """E32's blind audit binds the saved O trees, E31 pairs and E30 files."""
    folder = args.groups/'audit32'
    index = old._read(folder/'seal.json', BASE)
    pairs = old._read(args.parts/'pairs.json', base.BASE)['recordings'][name]
    record = old._read(folder/(name+'.json'), index['recordings'][name])
    seal = old._read(args.groups/name/'seal.json', record['source'])
    control = old._read(base.folder(args,name)/'seal.json', pairs['seal'])
    if (index['code'] != base.sources() or index['baseline'] != base.BASE
            or seal['name'] != name or control['inputs'] != seal['inputs']):
        raise ValueError('Different E32 evidence')
    return control, record['checks'], seal['trees']


def compact(raw):
    """As in E32 compact(): preserve part handles through the peer size filter."""
    parts = []
    for i, patch in enumerate(raw['surfaces']):
        for node in base._nodes(dict(surfaces=[patch])):
            owner = node.owner if patch.get('entity_id') is not None else f'part:{i}'
            parts.append(dict(points_camera=node.points, quality=1., entity_id=owner,
                              local_id=str(patch['local_id'])))
    view = dict(raw, surfaces=parts)
    old_peer = base.landmarks(view)
    new_peer = matcher.describe(view).objects
    ids = [s['local_id'] for s,_ in old._surfaces(view,old_peer)] if old_peer is not None else []
    return old_peer, new_peer, ids


def parts(frame, tree, query, peer):
    raw = old._raw(frame)
    result = {}
    for previous, current in ('JI', 'ON'):
        view = raw if previous=='J' else base.con.apply(raw,tree,'O')
        a = b = x = y = None
        ids = []
        if query:
            a = old.corr.query(view).objects
            x = matcher.query(view).objects
        if peer:
            b, y, ids = compact(view)
        for before, after in ((a,x),(b,y)):
            if (before is None) != (after is None) or (before is not None and any(
                    not np.array_equal(getattr(before,k),getattr(after,k))
                    for k in ('points','owners','centers','color','radius'))):
                raise ValueError('Different candidate surfaces or grouping')
        result[previous] = a,b,ids
        result[current] = x,y,ids
    return result


def budget(a, b, report):
    """No parent's combined influence may exceed its strongest match."""
    groups = defaultdict(list)
    for k,p in enumerate(report.pairs):
        strength = p.affinity*a.scale[p.i]*np.sqrt(a.reliability[p.i]*b.reliability[p.j])
        groups['query',a.owners[p.i]].append((k,strength,p.vote))
        groups['peer',b.owners[p.j]].append((k,strength,p.vote))
    for group in groups.values():
        idx, strengths, votes = zip(*group)
        if min(votes) < 0 or sum(votes) > max(strengths)+1e-12:
            raise ValueError('Exceeded parent budget')
        if np.any(report.agreement[np.ix_(idx,idx)]):
            raise ValueError('Shared parent reinforces itself')


def match(control, left, right, T):
    rows, affinity, votes, score = {}, {}, {}, {}
    for arm in ARMS:
        a = left[arm][0]
        b, ids = right[arm][1:]
        engine = old.corr if arm in 'JO' else matcher
        report = engine.correspond(a,b,T)
        pairs = report.pairs
        rows[arm] = [[a.parts[p.i]['local_id'],ids[p.j]] for p in pairs]
        if any(len({pair[k] for pair in rows[arm]}) != len(pairs) for k in (0,1)):
            raise ValueError('Part assigned twice')
        if arm in 'JO':
            if rows[arm] != control[arm]:
                raise ValueError('Different control assignments')
        else:
            budget(a,b,report)
            affinity[arm] = [p.affinity for p in pairs]
            votes[arm] = [p.vote for p in pairs]
            score[arm] = report.score
    if rows['I'] != rows['N'] or affinity['I'] != affinity['N']:
        raise ValueError('Grouping changed discovery')
    return dict(rows=rows, affinity=affinity, votes=votes, score=score)


def frozen(frames, pred, trees, checks):
    plan = old.Proposals(frames,pred)
    hosts = {f['id']:f for f in frames}
    queries = {c['q'] for c in checks}
    peers = {c['t'] for c in checks}
    views = {k:parts(hosts[k],trees[k],k in queries,k in peers) for k in queries | peers}
    if len(checks) != pred['G']['stats'].get('placed',0):
        raise ValueError('Incomplete G placements')
    output = []
    for c in checks:
        q,t = c['q'],c['t']
        trace = plan.trace(q,t)
        if trace['reason'] != 'ranked':
            raise ValueError('Not a G search-time placement')
        T = np.linalg.inv(hosts[t]['local']) @ (trace['placement'] @ hosts[q]['local'])
        data = match(c['rows'],views[q],views[t],T)
        output.append(dict(check=c['check'],q=q,t=t,**data))
    return output


def predict(args, name):
    code = sources()
    seal, checks, digest = inputs(args,name)
    parent = base.folder(args,name)
    pred = {k:old._read(parent/(k+'.json'),seal['hashes'][k]) for k in ('G','S','CL')}
    trees = old._read(args.groups/name/'trees.json',digest)
    frames = old.load_scene(name,args.indoor,old.sim.RUNTIME,receipt=seal['inputs'])
    data = frozen(frames,pred,trees,checks)
    if code != sources():
        raise ValueError('Method changed during audit')
    dest = args.output/'audit33'/(name+'.json')
    old._write(dest, dict(name=name, checks=data, code=code, baseline=BASE))
    print(name,len(data),'fixed checks',flush=True)


def inventory(args):
    code, recordings = sources(), {}
    for name in old.SCENES:
        path = args.output/'audit33'/(name+'.json')
        digest = old.sim.sha(path)
        row = old._read(path,digest)
        if row['code'] != code or row['baseline'] != BASE or row['name'] != name:
            raise ValueError('Different blind audit')
        recordings[name] = digest
    return dict(code=code, recordings=recordings, baseline=BASE)


def membership(c):
    """Compare exact assignments within one ordered camera pair."""
    groups = {k:set(map(tuple,c['rows'][k])) for k in ARMS}
    if any(len(groups[k]) != len(c['rows'][k]) for k in ARMS):
        raise ValueError('Duplicate part assignment')
    if c['rows']['I'] != c['rows']['N'] or c['affinity']['I'] != c['affinity']['N']:
        raise ValueError('Grouping changed discovery')
    for key in CONTRASTS:
        left, right = (groups[k] for k in key)
        groups[key+'.added'] = right-left
        groups[key+'.lost'] = left-right
    groups['JO.recovered'] = groups['JO.lost'] & groups['N']
    groups['JO.unrecovered'] = groups['JO.lost'] - groups['N']
    groups['N.novel'] = groups['N'] - (groups['J'] | groups['O'])
    return groups


def union(checks):
    """Prepare a single E31 assessment for all arms, independent of votes."""
    if (len({(c['q'],c['t']) for c in checks}) != len(checks)
            or len({c['check'] for c in checks}) != len(checks)):
        raise ValueError('Repeated camera pair or check')
    output = []
    for c in checks:
        keys = set.union(*(set(map(tuple,pairs)) for pairs in c['rows'].values()))
        rows = [[a,b,True,False] for a,b in sorted(keys)]
        output.append(dict(check=c['check'],q=c['q'],t=c['t'],rows=rows))
    return output


def compare(checks, scored):
    by_key = {(r['check'],r['a'],r['b']):r for r in scored}
    if len(by_key) != len(scored):
        raise ValueError('Duplicate correspondence verdict')
    rows, changes, labels = defaultdict(list), Counter(), []
    for c in checks:
        groups = membership(c)
        keys = sorted(set.union(*(groups[k] for k in ARMS)))
        lookup = {pair:by_key.pop((c['check'],*pair)) for pair in keys}
        labels.append(dict(q=c['q'],t=c['t'],rows=[
            {k:r[k] for k in ('a','b','geometry','label')} for r in lookup.values()]))
        for key,pairs in groups.items():
            rows[key].extend(lookup[k] for k in pairs)
        for key in CONTRASTS:
            changes[key] += int(groups[key[0]] != groups[key[1]])
        changes['IN.affinity'] += int(c['affinity']['I'] != c['affinity']['N'])
        changes['IN.score'] += int(c['score']['I'] != c['score']['N'])
        changes['IN.votes'] += int(c['votes']['I'] != c['votes']['N'])
        changes['IN.pair_votes'] += sum(u!=v for u,v in zip(c['votes']['I'],c['votes']['N'],strict=True))
    if by_key:
        raise ValueError('Unbound judgments')
    return rows,changes,labels


def judge(args, name, digest):
    data = old._read(args.output/'audit33'/(name+'.json'),digest)
    seal, control, _ = inputs(args,name)
    checks = data['checks']
    for c,prev in zip(checks,control,strict=True):
        if (any(c[k] != prev[k] for k in ('check','q','t'))
                or any(c['rows'][k] != prev['rows'][k] for k in 'JO')):
            raise ValueError('Different E32 checks')
    scored, meta = [], {}
    if checks:
        receipt = seal['inputs']
        frames = old.load_scene(name,args.indoor,old.sim.RUNTIME,receipt=receipt)
        scored,meta = old.assess(name,frames,receipt,union(checks),args.archives)
    rows,changes,labels = compare(checks,scored)
    print(name,len(checks),'checks',len(rows.get('N',[])),'pairs',flush=True)
    return rows,changes,labels,meta


def summarize(results):
    rows, changes, n = defaultdict(list), Counter(), 0
    for table, counts, labels, _ in results:
        for key, items in table.items():
            rows[key].extend(items)
        n += len(labels)
        changes.update(counts)
    fixed = {k:old.summary(items)['treatment'] for k,items in rows.items()}
    return dict(checks=n,fixed=fixed,changed=dict(changes))


def score(args, pool):
    path = args.output/'audit33/seal.json'
    digest = old.sim.sha(path)
    seal = old._read(path,digest)
    if seal != inventory(args):
        raise ValueError('Audit predictions changed')
    jobs = {k:pool.submit(judge,args,k,seal['recordings'][k]) for k in old.SCENES}
    results = {k:v.result() for k,v in jobs.items()}
    if seal != inventory(args) or old.sim.sha(path) != digest:
        raise ValueError('Changed files during scoring')
    scenes = {k:summarize([r]) for k,r in results.items()}
    baseline = old._read(old.sim.GAZEBO/'baselines/object-guided-consolidation-20261217/audit.json')
    if baseline['seal'] != BASE:
        raise ValueError('Different E32 control seal')
    for name,row in scenes.items():
        prev = baseline['scenes'][name]
        if (row['checks'] != prev['checks'] or (row['checks'] and any(
                row['fixed'][k] != prev['fixed'][k] for k in ('J','O','JO.added','JO.lost')))):
            raise ValueError('Different E32 control scores: '+name)
    cohorts = {key:summarize([r for k,r in results.items() if old.cohort(k)==key])
               for key in ('aria','replica','maze','twins')}
    labels = dict(seal=digest,recordings={k:v[2] for k,v in results.items()})
    audit = dict(seal=digest,baseline=BASE,code=seal['code'],scenes=scenes,cohorts=cohorts,
                 labels=sha256(old._encode(labels)).hexdigest(),
                 references={k:v[3] for k,v in results.items()})
    return {'audit.json':audit,'labels33.json':labels}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['predict','seal','score','check'])
    for p in ('indoor','runs','mazes','parts','groups','output'):
        parser.add_argument(p,type=Path)
    parser.add_argument('--archives',type=Path)
    parser.add_argument('--scenes',nargs='+',choices=old.SCENES)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    directory = args.output/'audit33'
    if args.scenes and args.stage!='predict':
        parser.error('Only predictions may be sharded')
    if args.stage=='seal':
        old._write(directory/'seal.json',inventory(args))
        return
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.stage=='predict':
            directory.mkdir(exist_ok=True)
            jobs = [pool.submit(predict,args,k) for k in args.scenes or old.SCENES]
            for job in jobs:
                job.result()
            return
        if not args.archives:
            parser.error('Supply Replica ZIP folder via --archives')
        for filename, result in score(args,pool).items():
            target = args.output/filename
            if args.stage=='check':
                if result != old._read(target):
                    raise ValueError(filename+' did not reproduce')
            else:
                old._write(target,result)


if __name__ == '__main__':
    main()

"""E32 diagnostic: local grouping vs part matches at frozen E30 placements.

No camera references or labels are opened by predict. This audit scores the
same *parts*, not parents as if they were measured object IDs. For local
groups count the entire equivalence relation, not only the edges that caused
unions. A mixed group incurs every resulting cross-instance pair. Auxiliary
masks never enter the eligible denominator or the cross-rover matcher.
"""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np

import collab_consolidation32 as con
from collab_scene_context import _nodes
from collab_landmarks30 import landmarks
import part_audit31 as old


STAGES = 'JDFO'
BASE = '75593110efdab50c42ffe44970dd86a967ab73a6ff9a3ca375d24fe1b4a45b2d'
CONTRASTS = ('JD', 'DF', 'FO', 'JO')


def sources():
    files = [Path(con.__file__), Path(__file__)]
    return dict(old._sources(), **{p.name:old.sim.sha(p) for p in files})


def compact(raw):
    """As in inspect_proposals._view, never expose untransmitted landmarks."""
    parts = []
    for i, patch in enumerate(raw['surfaces']):
        for node in _nodes(dict(surfaces=[patch])):
            owner = node.owner if patch.get('entity_id') is not None else f'part:{i}'
            parts.append(dict(points_camera=node.points, quality=1., entity_id=owner,
                              local_id=str(patch['local_id'])))
    view = dict(raw, surfaces=parts)
    obj = landmarks(view)
    ids = [s['local_id'] for s,_ in old._surfaces(view, obj)] if obj is not None else []
    return obj, ids


def parts(frame, tree, peer):
    """Compute each requested representation without using another camera."""
    raw = old._raw(frame)
    versions, groups = {}, {}
    previous = None
    for stage in STAGES:
        view = raw if stage == 'J' else con.apply(raw, tree, stage)
        signature = tuple((str(p['local_id']), p.get('entity_id')) for p in view['surfaces'])
        if previous != signature:
            query = old.corr.query(view).objects
            if peer:
                remote, ids = compact(view)
            else:
                remote, ids = None, []
            previous = signature
        versions[stage] = query, remote, ids
        owners = {} if query is None else {
            p['local_id']:int(owner) for p,owner in zip(query.parts, query.owners, strict=True)}
        if stage != 'J' and owners.keys() != groups['J'].keys():
            raise ValueError('Part eligibility changed')
        if tree['aux'] and set(tree['aux']) & owners.keys():
            raise ValueError('Auxiliary mask entered matching')
        groups[stage] = owners
    return versions, groups


def frozen(frames, pred, trees, baseline):
    """Replay all alternatives on the same G pairs, before their native fit."""
    plan = old.Proposals(frames, pred)
    hosts = {f['id']:f for f in frames}
    if trees.keys() != hosts.keys():
        raise ValueError('Unbound grouping trees')
    peers = {check['t'] for check in baseline}
    views, groups = {}, {}
    for key, frame in hosts.items():
        views[key], groups[key] = parts(frame, trees[key], key in peers)
    output = []
    if len(baseline) != pred['G']['stats'].get('placed', 0):
        raise ValueError('Expected every placed E30 check')
    for check in baseline:
        q, t = check['q'], check['t']
        trace = plan.trace(q,t)
        if trace['reason'] != 'ranked':
            raise ValueError('Not a pre-fit placement')
        T = np.linalg.inv(hosts[t]['local']) @ (trace['placement'] @ hosts[q]['local'])
        rows = {}
        for stage in STAGES:
            a = views[q][stage][0]
            b, ids = views[t][stage][1:]
            pairs = old.corr.correspond(a,b,T).pairs
            rows[stage] = [[a.parts[p.i]['local_id'],ids[p.j]] for p in pairs]
        if rows['J'] != [r[:2] for r in check['rows']]:
            raise ValueError('Different E31 control assignments')
        output.append(dict(check=check['check'], q=q, t=t, rows=rows))
    return dict(groups=groups, checks=output)


def folder(args,name):
    return (args.mazes if name in old.MAZE else args.runs)/name


def predict(args, name):
    from consolidation_replay32 import sources as replay_sources
    code = sources()
    parent = folder(args,name)
    directory = args.output/name
    baseline = old._read(args.parts/'pairs.json', BASE)
    saved = baseline['recordings'][name]
    base = old._read(parent/'seal.json', saved['seal'])
    seal = old.sim.sha(directory/'seal.json')
    trial = old._read(directory/'seal.json', seal)
    if (baseline['code'] != old._sources() or base['inputs'] != trial['inputs']
            or trial['name'] != name or trial['code'] != replay_sources()):
        raise ValueError('Recording or method changed')
    pred = {k:old._read(parent/(k+'.json'), base['hashes'][k]) for k in ('G','S','CL')}
    trees = old._read(directory/'trees.json', trial['trees'])
    frames = old.load_scene(name,args.indoor,old.sim.RUNTIME,receipt=trial['inputs'])
    data = frozen(frames,pred,trees,saved['checks'])
    if code != sources():
        raise ValueError('Method changed during audit')
    dest = args.output/'audit32'/(name+'.json')
    old._write(dest, dict(data, source=seal, code=code, baseline=BASE))
    print(name,len(frames),'frames',len(data['checks']),'fixed checks',flush=True)


def connected(owners):
    groups = defaultdict(list)
    for part,owner in owners.items():
        groups[owner].append(part)
    return {pair for parts in groups.values() for pair in combinations(sorted(parts),2)}


def local_counts(counts, groups, tree, labels, instances):
    """All count units are frame-local: parts, unordered pairs, or source edges."""
    def grade(key, a, b):
        x, y = labels[a], labels[b]
        counts[key+'.'+old.agreement(x,y)] += 1
        if x and y and x != y and instances:
            counts[key+'.conflict/'+','.join(sorted((instances[x],instances[y])))] += 1

    counts['frames'] += 1
    counts['eligible'] += len(groups['J'])
    counts['labeled'] += sum(bool(labels[k]) for k in groups['J'])
    counts['aux_masks'] += len(tree['aux'])
    for link in tree['links']:
        a,b = link['a'], link['b']
        kind = link['kind']
        bucket = 'aux' if a in tree['aux'] or b in tree['aux'] else 'native'
        grade('edges.'+kind+'.'+bucket,a,b)

    pairs = {stage:connected(row) for stage,row in groups.items()}
    keys = sorted(groups['J'])
    pots = {k for k in keys if instances.get(labels[k],'').startswith('tile_atrium/terracotta_')}
    adjacent = {(a,b) for a,b in combinations(sorted(pots),2) if labels[a]!=labels[b]}
    counts['distinct_pots.frames'] += int(bool(adjacent))
    counts['distinct_pots.pairs'] += len(adjacent)
    counts['same_label_pairs'] += sum(n*(n-1)//2 for k,n in
                                     Counter(labels[x] for x in keys).items() if k)
    for stage, group in pairs.items():
        counts[stage+'.owners'] += len(set(groups[stage].values()))
        counts[stage+'.joined_distinct_pots'] += len(group & adjacent)
        counts[stage+'.frames_joining_distinct_pots'] += int(bool(group & adjacent))
        for a,b in group:
            grade(stage+'.joined',a,b)
    for contrast in CONTRASTS:
        left,right = [pairs[s] for s in contrast]
        counts[contrast+'.changed_frames'] += int(left!=right)
        for a,b in right-left:
            grade(contrast+'.added',a,b)
        for a,b in left-right:
            grade(contrast+'.lost',a,b)


def across(name,checks,surfaces):
    """Count once per (camera pair, source part, target part), not per vote."""
    rows = defaultdict(list)
    changed = Counter()
    for c in checks:
        groups = {s:set(map(tuple,ids)) for s,ids in c['rows'].items()}
        if any(len(pairs) != len(c['rows'][k]) for k,pairs in groups.items()):
            raise ValueError('Repeated assignment in one check')
        scored = {}
        for a,b in sorted(set.union(*groups.values())):
            x,p = surfaces[c['q'],a]
            y,q = surfaces[c['t'],b]
            scored[a,b] = dict(scene=name, check=c['check'], query=x, peer=y,
                               label=old.agreement(x,y), geometry=old.geometry(p,q))
        for stage,keys in groups.items():
            rows[stage].extend(scored[k] for k in keys)
        for contrast in CONTRASTS:
            left,right = [groups[s] for s in contrast]
            changed[contrast] += int(left!=right)
            rows[contrast+'.added'].extend(scored[k] for k in right-left)
            rows[contrast+'.lost'].extend(scored[k] for k in left-right)
    return rows, changed

def judge(args,name):
    directory = args.output/name
    blind = old._read(args.output/'audit32'/(name+'.json'))
    trial = old._read(directory/'seal.json', blind['source'])
    trees = old._read(directory/'trees.json', trial['trees'])
    receipt = trial['inputs']
    frames = old.load_scene(name,args.indoor,old.sim.RUNTIME,receipt=receipt)
    if name in old.CLIPS and blind['checks']:
        raise ValueError('No reference for a twin placement')
    surfaces, hashes, local = {}, {}, Counter()
    needed = defaultdict(set)
    for check in blind['checks']:
        for pairs in check['rows'].values():
            for a,b in pairs:
                needed[check['q']].add(a)
                needed[check['t']].add(b)
    with ExitStack() as stack:
        instances = {}
        if name in old.CLIPS:
            gt, image, meta = {}, lambda _:None, {}
        else:
            gt,image,meta = old.judge_inputs(name,frames,receipt,args.archives,stack)
        if name in old.MAZE:
            import object_truth
            path = old.sim.RUNTIME/name/'world/crossmaps_lab.sdf'
            instances = object_truth.ObjectTruth.from_sdf(path, physical_surfaces=True).instances
        for frame in frames:
            key = frame['id']
            tree, groups = trees[key], blind['groups'][key]
            labels = image(frame)
            if labels is not None:
                hashes[key] = sha256(labels.tobytes()).hexdigest()
            wanted = set(groups['J']) | needed[key] | {
                edge[end] for edge in tree['links'] for end in ('a','b')}
            ids = {}
            for part in frame['parts']:
                part_id = part['id']
                if part_id not in wanted:
                    continue
                if part_id in ids:
                    raise ValueError('Ambiguous part')
                points, held = old.dense_points(frame,part['points'])
                ids[part_id] = old.project(points,frame['K'],labels) if len(points)>=8 else None
                if part_id in needed[key]:
                    if len(points)<8:
                        raise ValueError('Incomplete correspondence evidence')
                    world = held @ gt[key][:3,:3].T + gt[key][:3,3]
                    surfaces[key,part_id] = ids[part_id], world
            if ids.keys() != wanted:
                raise ValueError('Missing source evidence')
            local_counts(local,groups,tree,ids,instances)
    meta['maps'] = sha256(old._encode(hashes)).hexdigest()
    rows,changed = across(name,blind['checks'],surfaces)
    print(name,len(blind['checks']),'checks,',local['JO.changed_frames'],'changed views',flush=True)
    return local,rows,changed,len(blind['checks']),meta


def summarize(results):
    local,tab,changes = Counter(),defaultdict(list),Counter()
    checks = 0
    for counts,rows,changed,n,_ in results:
        local.update(counts)
        for k,r in rows.items():
            tab[k].extend(r)
        changes.update(changed)
        checks += n
    # Match the E31 totals, including scene/check de-duplication, exactly.
    fixed = {k:old.summary([dict(row,old=True,expanded=False) for row in rows])['treatment']
             for k,rows in tab.items()}
    return dict(local=dict(local), fixed=fixed, checks=checks, changed=dict(changes))


def inventory(args):
    from consolidation_replay32 import sources as replay_sources
    code = sources()
    entries = {}
    for name in old.SCENES:
        path = args.output/'audit32'/(name+'.json')
        row = old._read(path)
        trial = old._read(args.output/name/'seal.json',row['source'])
        if (row['code'] != code or row['baseline'] != BASE or trial['name'] != name
                or trial['code'] != replay_sources()
                or old.sim.sha(args.output/name/'trees.json') != trial['trees']):
            raise ValueError('Different consolidation experiment')
        entries[name] = old.sim.sha(path)
    return dict(code=code, recordings=entries, baseline=BASE)


def score(args,pool):
    path = args.output/'audit32/seal.json'
    if old._read(path) != inventory(args):
        raise ValueError('Audit predictions changed')
    jobs = {name:pool.submit(judge,args,name) for name in old.SCENES}
    results = {name:job.result() for name,job in jobs.items()}
    if old._read(path) != inventory(args):
        raise ValueError('Changed files during scoring')
    scenes = {name:summarize([result]) for name,result in results.items()}
    base = old._read(old.sim.GAZEBO/'baselines/object-guided-correspondence-20261217/parts.json')
    for name,r in scenes.items():
        if r['checks'] != base['checks'][name] or (r['checks'] and
                r['fixed']['J'] != base['scenes'][name]['treatment']):
            raise ValueError('Different E31 control scores: '+name)
    cohorts = {key:summarize([r for name,r in results.items() if old.cohort(name)==key])
               for key in ('aria','replica','maze','twins')}
    return dict(seal=old.sim.sha(path), baseline=BASE, code=sources(), scenes=scenes,
                references={k:v[-1] for k,v in results.items()}, cohorts=cohorts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['predict','seal','score','check'])
    for p in ('indoor','runs','mazes','parts','output'):
        parser.add_argument(p,type=Path)
    parser.add_argument('--archives',type=Path)
    parser.add_argument('--scenes',nargs='+',choices=old.SCENES)
    parser.add_argument('--workers',type=int,default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    directory = args.output/'audit32'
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
        data = score(args,pool)
        path = args.output/'audit.json'
        if args.stage=='check':
            if data != old._read(path):
                raise ValueError('Audit did not reproduce')
        else:
            old._write(path,data)


if __name__ == '__main__':
    main()

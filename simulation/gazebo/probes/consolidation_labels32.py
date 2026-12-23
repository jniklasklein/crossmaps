"""E32 post-hoc display only: bind local link labels to the sealed grouping audit.

Never imported during selection or matching. Export direct edges in their
original order; no depth, images, camera poses or truth maps leave the judge.
Replica numbers identify semantic classes, not individual physical objects.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from hashlib import sha256
from pathlib import Path

import consolidation_audit32 as audit
import part_audit31 as old


def labels(args, name):
    report = old._read(args.output/'audit.json')
    scene = args.output/name
    blind = old._read(args.output/'audit32'/(name+'.json'))
    trial = old._read(scene/'seal.json', blind['source'])
    trees = old._read(scene/'trees.json', trial['trees'])
    frames = old.load_scene(name,args.indoor,old.sim.RUNTIME,receipt=trial['inputs'])
    source = 'instance' if name in old.MAZE else 'class'
    instances = {}
    if source == 'instance':
        import object_truth
        path = old.sim.RUNTIME/name/'world/crossmaps_lab.sdf'
        instances = object_truth.ObjectTruth.from_sdf(path, physical_surfaces=True).instances

    recordings, hashes, counts = {}, {}, Counter()
    with ExitStack() as stack:
        _, image, meta = old.judge_inputs(name,frames,trial['inputs'],args.archives,stack)
        for frame in frames:
            key = frame['id']
            tree = trees[key]
            rows = recordings[key] = []
            pixels = image(frame)
            hashes[key] = sha256(pixels.tobytes()).hexdigest()
            wanted = {link[k] for link in tree['links'] for k in ('a','b')}
            ids = {}
            if not wanted:
                continue
            for part in frame['parts']:
                part_id = part['id']
                if part_id not in wanted:
                    continue
                if part_id in ids:
                    raise ValueError('Ambiguous part')
                points, _ = old.dense_points(frame,part['points'])
                value = old.project(points,frame['K'],pixels) if len(points)>=8 else None
                if source == 'instance' and value is not None:
                    value = instances[value]
                ids[part_id] = value
            for link in tree['links']:
                a,b,kind = link['a'],link['b'],link['kind']
                x,y = ids[a],ids[b]
                verdict = old.agreement(x,y)
                rows.append(dict(a=a,b=b,kind=kind,label=verdict,source=source,left=x,right=y))
                bucket = 'aux' if a in tree['aux'] or b in tree['aux'] else 'native'
                category = f'edges.{kind}.{bucket}.'
                counts[category+verdict] += 1
                if source == 'instance' and verdict == 'disagree':
                    counts[category+'conflict/'+','.join(sorted((x,y)))] += 1

    meta['maps'] = sha256(old._encode(hashes)).hexdigest()
    expected = {k:v for k,v in report['scenes'][name]['local'].items() if k.startswith('edges.')}
    if (meta != report['references'][name] or dict(counts) != expected
            or recordings.keys() != trees.keys()):
        raise ValueError('Labels do not reproduce the sealed local audit: '+name)
    print(name,len(recordings),sum(map(len,recordings.values())),flush=True)
    return recordings


def bind(args):
    directory = args.output
    seal = directory/'audit32/seal.json'
    audit_hash = old.sim.sha(directory/'audit.json')
    report = old._read(directory/'audit.json',audit_hash)
    if (report['baseline'] != audit.BASE or report['code'] != audit.sources()
            or old._read(seal,report['seal']) != audit.inventory(args)):
        raise ValueError('Changed grouping audit')
    return report['seal'],audit_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('indoor','output','archives'):
        parser.add_argument(key,type=Path)
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    seal,digest = bind(args)
    names = [name for name in old.SCENES if old.cohort(name) in ('maze','replica')]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = {k:pool.submit(labels,args,k) for k in names}
        recordings = {k:task.result() for k,task in jobs.items()}
    if bind(args) != (seal,digest):
        raise ValueError('Changed scores during label export')
    target = args.output/'labels32.json'
    old._write(target, dict(seal=seal,recordings=recordings))
    print(old.sim.sha(target),target)


if __name__ == '__main__':
    main()

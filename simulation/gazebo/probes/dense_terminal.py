"""Rebuild E13's two-owner Terminal directory; refine only joint survivors."""
import argparse
import json
from pathlib import Path

from dense_indoor import revisit
from mv_directory import directory
from mv_replay import BASE, E12, cache_key, cases, decide, ev, score
from mv_verify import adaptive


def run(folder,out):
    if out.exists():
        raise FileExistsError(out)
    control = json.loads((E12/'terminal.json').read_bytes())['cases']
    frames, labels = {}, {}
    for key,views,truth in cases('terminal',folder,None):
        if [f['id'] for f in views]!=control[key]['order']:
            raise ValueError('Different exposure schedule')
        frames[key], labels[key] = views,truth
    visits = directory(frames)
    if set(control)!=set(visits):
        raise ValueError('Different visit inventory')
    cache, results = {}, {}
    for key,d in visits.items():
        first = control[key]['results']['first']['bytes']
        cap = first - d['bytes']
        if cap<0:
            raise ValueError('Directory exceeds budget')
        eligible = d['dino']['unique'] and d['material']['unique']
        result = dict(eligible=eligible, directory=d, cap=first, bytes=d['bytes'],
                      packet_bytes=0, candidate=None, photo=None)
        results[key] = result
        if not eligible:
            continue
        views = frames[key]
        sides = [[f for f in views if f['robot_id']==r]
                 for r in sorted({v['robot_id'] for v in views})]
        keys = tuple(cache_key(f) for f in sides)
        with ev.worker_settings(len(views)):
            for h,inputs in zip(keys,sides):
                if h not in cache:
                    cache[h] = adaptive(inputs)
            maps,policies = zip(*(cache[h] for h in keys))
            row = decide(*maps,cap)
            ix = row['picks']['tracked']
            result.update(packet_bytes=row['bytes'],bytes=d['bytes']+row['bytes'],
                          local=row['local'],inputs=keys,policies=policies,
                          candidate=revisit(maps,row),
                          photo=None if ix is None else row['records'][ix]['photo'])
            if result['bytes']>first:
                raise ValueError('Submaps exceed budget')
        print(key, result['bytes'], result['photo'], flush=True)
    # Bind the schedule and selected inputs before opening any grading labels.
    historical = json.loads((BASE/'object-guided-submaps-20261215'/
                             'terminal-adaptive.json').read_bytes())
    for key, result in results.items():
        prior = historical[key]
        if any(result['directory'][k]!=prior[k] for k in ('bytes','dino','material')):
            raise ValueError('Different E13 visit sketches: '+key)
        if not result['eligible']:
            continue
        first = prior['first']
        ix = first['picks']['tracked']
        c = result['candidate']
        if (result['packet_bytes']!=first['bytes'] or
                (ix is None)!=(c is None) or
                (c and first['records'][ix]['ids']!=c['ids'])):
            raise ValueError('Different E13 evidence: '+key)
        if c:
            ref = labels[key]()
            for name in ('seed','T'):
                pick = dict(ids=c['ids'],T=c[name])
                score(dict(records=[pick]),ref)
                result[name] = {k:v for k,v in pick.items() if k not in ('ids','T')}
    with out.open('x') as stream:
        json.dump(ev.plain(results),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))

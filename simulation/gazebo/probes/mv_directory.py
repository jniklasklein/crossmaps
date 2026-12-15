"""Cross-visit veto: consume only appearance sketches from the same two owners."""
import argparse
import json
from pathlib import Path

from terminal_active import material_score, paired_score, similarity, unique
from mv_replay import cases, E12, ev, local, decide, score, cache_key
from mv_verify import adaptive


def directory(inputs):
    visits = {}
    membership = {}
    for key,frames in inputs.items():
        area = []
        for robot in sorted({f['robot_id'] for f in frames}):
            views = [f for f in frames if f['robot_id']==robot]
            visit = (robot,tuple(f['id'] for f in views))
            visits.setdefault(visit,views)
            area.append(visit)
        membership[key] = area
    frames = []
    members = {}
    for key,v in visits.items():
        members[key] = list(range(len(frames),len(frames)+len(v)))
        frames.extend(v)
    dino = similarity([f['global_descriptor'] for f in frames])
    material = material_score(frames,dino)
    results = {}
    for key,(a,b) in membership.items():
        ours = {a[0],b[0]}
        alternatives = [k for k in members if k[0] in ours and k not in (a,b)]
        costs = sum(len(v) for k,v in members.items() if k[0] in ours)*(384*2+144+8)
        row = dict(bytes=costs,others=len(alternatives))
        for name,m in [('dino',dino),('material',material)]:
            s = paired_score(m,members[a],members[b])
            rival = max((paired_score(m,members[x],members[k]) for x in (a,b)
                         for k in alternatives),default=None)
            row[name] = dict(score=s,rival=rival,unique=bool(unique(s,rival)))
        results[key] = row
    return results

def run(group,folder,out,extra,auto=False):
    if out.exists():
        raise FileExistsError(out)
    inputs,refs = {},{}
    for name,v,truth in cases(group,folder,extra):
        inputs[name] = v
        refs[name] = truth()
    directory_rows = directory(inputs)
    control = json.loads((E12/(group+'.json')).read_bytes())['cases']
    if set(control)!=set(directory_rows):
        raise ValueError('Different visit inventory')
    local_cache = {}
    print(group,len(directory_rows),'visits',flush=True)
    for k,row in directory_rows.items():
        if row['material']['unique'] or row['dino']['unique'] or k=='terminal-000-002':
            # Include E12's known alias in a diagnostic even if screened out.
            views = inputs[k]
            assert [f['id'] for f in views]==control[k]['order']
            with ev.worker_settings(len(views)):
                maps, policies = [], []
                for robot in sorted({f['robot_id'] for f in views}):
                    frames = [f for f in views if f['robot_id']==robot]
                    digest = cache_key(frames)
                    if digest not in local_cache:
                        local_cache[digest] = adaptive(frames) if auto else (local(frames),'recent')
                    submaps, policy = local_cache[digest]
                    maps.append(submaps)
                    policies.append(policy)
                if auto:
                    row['policies'] = policies
                checks = {}
                for level in ('first','early4'):
                    cap = control[k]['results'][level]['bytes']-row['bytes']
                    result = decide(*maps,cap,checks)
                    score(result,refs[k])
                    row[level] = result
            print(k,[(r['outcome'],r['fits'],r['stable'],round(r['photo'],2),r['veto'])
                      for r in row['early4']['records']],flush=True)
    with out.open('x') as stream:
        json.dump(ev.plain(directory_rows),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('group',choices=['survey','held','terminal'])
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--extra',type=Path)
    parser.add_argument('--auto',action='store_true')
    run(**vars(parser.parse_args()))

"""Remove the gallery time cue; independently grade every fit behind the chosen link."""
import argparse
import json
from pathlib import Path

from mv_replay import cases, decide, E12, ev, grade, local, score, survey, twin
from mv_verify import adaptive


def routes(folder, continuous=False):
    for name in twin.RUNS:
        path = folder/'archived-recordings'/('benchmark-'+name)/'evidence'
        frames,windows,ref = twin._load(folder/name,path)
        yield 'twin_'+name.split('-')[-1]+'_route',frames if continuous else survey(frames)[0],lambda ref=ref:ref


def verify(views,control,truth,continuous=False,stops=False,auto=False):
    if [v['id'] for v in (survey(views)[0] if continuous or stops else views)]!=control['order']:
        raise ValueError('Different visit order')
    result = {}
    with ev.worker_settings(len(views)):
        streams = [[v for v in views if v['robot_id']==r]
                   for r in sorted({v['robot_id'] for v in views})]
        if auto:
            maps, policies = zip(*(adaptive(f) for f in streams))
        else:
            maps = [local(f,64 if continuous else 16,stops) for f in streams]
        checks = {}
        for level in ('first','early4' if 'early4' in control['results'] else 'full'):
            limit = control['results'][level]['bytes']
            result[level] = decide(*maps,limit,checks)
            if auto:
                result[level]['policies'] = list(policies)
    ref = truth()
    grader = twin.grade if isinstance(ref,twin.Reference) else grade
    for row in result.values():
        score(row,ref)
        i = row['picks']['tracked']
        if i is None:
            continue
        selected = row['records'][i]
        a,b = selected['ids']
        corners = []
        for x in a:
            for y in b:
                T = checks[x,y]
                if T is not None:
                    fit = dict(ok=True,T_target_source=T)
                    corners.append(dict(pair=[x,y],outcome=grader(ref,x,y,fit)))
        assert len(corners)==selected['fits']
        row['support'] = corners
    return result


def run(aria,twins,out,continuous=False,stops=False,auto=False):
    if out.exists():
        raise FileExistsError(out)
    results = {}
    jobs = [('twins',routes(twins,continuous or stops or auto))]
    if not (continuous or stops):
        jobs.extend([('twins',cases('twins',twins,None)), ('aria',cases('aria',aria,None))])
    for family,batch in jobs:
        controls = json.loads((E12/(family+'.json')).read_bytes())['cases']
        for name,views,truth in batch:
            if not auto and name.endswith(('_hold','_turn')):
                continue
            result = verify(views,controls[name],truth,continuous or (auto and name.endswith('_route')),stops,auto)
            results[name] = result
            print(name,[(k,r['bytes'],r['picks'],[s['outcome'] for s in r.get('support',[])])
                        for k,r in result.items()],flush=True)
    with out.open('x') as stream:
        json.dump(ev.plain(results),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    arm = parser.add_mutually_exclusive_group()
    arm.add_argument('--continuous',action='store_true')
    arm.add_argument('--stops',action='store_true')
    arm.add_argument('--auto',action='store_true')
    for name in ('aria','twins','out'):
        parser.add_argument(name,type=Path)
    run(**vars(parser.parse_args()))

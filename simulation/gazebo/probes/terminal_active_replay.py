"""Replay E8 archive challenges. The planner is not given grading labels."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

import terminal_motion_replay as e7
from terminal_active import Directory, cache_key, cold_start, endpoints, material_score, similarity, unique
from terminal_active_witness import Witness
from terminal_uncertain_cycles import supports
from collab_retrieval_exchange import _encode_evidence

E7 = e7.REFERENCE.parent.parent/'object-guided-uncertainty-20261215'
LINKS = e7.old.LINKS
FIELDS = ('right_mask','wrong_mask','attempts','fetches','bytes','no_fit','no_certificate','witness_failed','checks')
ARMS = ('loop','direct','dino','reuse','passive','active','passive_rgbd','active_rgbd',
        'passive_any','active_any','passive_bundle','active_bundle')


def area(edge,visits):
    return endpoints(edge.frames[2:],visits)


def independent(edge,visits):
    return (len(set(edge.frames))==4 and
            endpoints(edge.frames[:2],visits)==area(edge,visits))


def compile_round(records,edges,order,visits):
    hits = e7.old.filter_records(records,order)
    blocked = {area(edges[i],visits) for i in hits['raw']-hits['union']}
    coherent = {i for i in hits['union'] if area(edges[i],visits) not in blocked}
    return blocked,coherent


def first(ids,edges,order):
    return {edges[i].link:i for i in e7.old.earliest(ids,edges,order)}


def covers(edges,i):
    a,b,c,d = edges[i].frames
    return (a,b),(c,d)


def insert(order,pair):
    """E7 confirmations are chronological. Reinsert, don't append an old fit."""
    if pair in order or pair[0]<=pair[1]:
        raise ValueError('Not a new chronological check')
    return {p:n for n,p in enumerate(sorted([*order,pair],key=lambda p:(p[0],order.get(p,len(order)))))}

def candidates(directory,allowed,order,blocked,coherent,edges,base,checked,cold):
    v = directory.visits
    present = {v[k] for k in allowed}
    if any(not set(directory.members[i]).issubset(allowed) for i in present):
        raise ValueError('Suppressed archive entry inside a visit')
    rivals = {}
    seen = defaultdict(list)
    for pair,transform in checked.items():
        a = endpoints(pair,v)
        if a in blocked:
            continue
        if a not in rivals:
            rivals[a] = directory.rivals(a,present)
        if unique(*rivals[a][1]):
            seen[a].append((pair,transform))

    clean = [i for i in coherent if independent(edges[i],v)]
    choices = dict(loop=base)
    for name,ids in [('direct',clean)]+[(name,[i for i in clean
                       if unique(*rivals[area(edges[i],v)][n])])
                       for n,name in enumerate(('dino','reuse'))]:
        choices[name] = first(ids,edges,order)|base
    for name in ARMS[4:]:
        choices[name] = choices['reuse'].copy()

    groups = defaultdict(list)
    for a,seeds in seen.items():
        link = tuple(sorted(e7.td.FLEET.index(directory.robots[i]) for i in a))
        if link not in choices['reuse']:
            groups[link].append((a,seeds))
    proposals = {}
    for link,options in groups.items():
        if len(options)!=1:
            continue  # Multiple credible locations: don't guess.
        a,seeds = options[0]
        peers = {directory.robots[i] for i in a}
        other = [k for k in sorted(allowed) if v[k] not in a and directory.robots[k] in peers]
        cached = {cache_key(directory.robots,p) for p in order} if cold else set()

        menu = directory.choose(seeds,order,allowed,cached,other)
        if menu:
            proposals[link] = menu
    return choices,proposals


def reuse_reply(directory,allowed,order,edges,records,link,seed,pair,bundle):
    """Expand only over stored local views. No additional peer payload.

    Score first-check and whole-visit rechecks separately. In both, allow
    corroboration with ANY independently checked anchor in the same visit.
    Recompute the encounter veto over every newly checked combination.
    """
    q,t = pair
    visit = directory.visits[q]
    extra = [pair]
    if bundle:
        for i in directory.members[visit]:
            if i in allowed and i!=q and i>t and (i,t) not in order:
                extra.append((i,t))
    new_order = order
    for p in extra:
        new_order = insert(new_order,p)
    _,valid = compile_round(records,edges,new_order,directory.visits)
    valid = [i for i in valid if edges[i].link==link and independent(edges[i],directory.visits)
             and area(edges[i],directory.visits)==endpoints(seed,directory.visits)
             and set(covers(edges,i)).intersection(extra)]
    return first(valid,edges,new_order).get(link),len(extra)


def decision(directory,allowed,order,initial,edges,base,read,records,witness,sizes,cold):
    checked = {p:read(p) for p in order if read(p) is not None}
    choices,menu = candidates(directory,allowed,order,*initial,edges,base,checked,cold)
    costs = {name:[0]*7 for name in ARMS}
    cached = {cache_key(directory.robots,p) for p in order}
    for link,requests in menu.items():
        for policy,(seed,pair,pred) in requests.items():
            fetch = int(cache_key(directory.robots,pair) not in cached)
            if cold and not fetch:
                raise ValueError('Expected previously uncached peer image')
            counts = [1,fetch,fetch*sizes[pair[1]],0,0,0,1]
            accepted = None
            if read(pair) is None:
                counts[3] = 1
            else:
                second = insert(order,pair)
                _,valid = compile_round(records,edges,second,directory.visits)
                # Only a certificate actually using the request AND its
                # designated independent anchor can unlock this link.
                new = [i for i in valid if edges[i].link==link and
                       set(covers(edges,i))=={seed,pair}]
                if not new:
                    counts[4] = 1
                else:
                    accepted = first(new,edges,second)[link]
                    choices[policy][link] = accepted
            stats = costs[policy]
            costs[policy] = [a+b for a,b in zip(stats,counts)]
            if accepted is not None:
                if witness.assess(*pair,pred):
                    choices[policy+'_rgbd'][link] = accepted
                else:
                    counts[5] = 1
            stats = costs[policy+'_rgbd']
            costs[policy+'_rgbd'] = [a+b for a,b in zip(stats,counts)]
            for kind in ('any','bundle'):
                other = policy+'_'+kind
                pick,n = reuse_reply(directory,allowed,order,edges,records,link,
                                     seed,pair,kind=='bundle')
                if pick is not None:
                    choices[other][link] = pick
                more = counts[:3]+[0,int(pick is None),0,n]
                costs[other] = [a+b for a,b in zip(costs[other],more)]
    return choices,costs


def blind(frames,records,orders,grid,dino,color,sizes,witness):
    visits = e7.old.clusters(frames)
    directory = Directory(frames,visits,dino,color)
    rover = [e7.td.FLEET.index(f['robot_id']) for f in frames]
    edges = [e7.old.Edge.decode(e7.old.Edge(rover[ids[2]],rover[ids[3]],tuple(ids),np.asarray(T)).packet())
             for ids,T,_ in records]

    def read(pair):
        q,t = pair
        fit = grid[frames[q]['id'],frames[t]['id']]
        return fit['T_target_source'] if fit['ok'] else None

    jobs = {}
    for cut,plan in enumerate(orders):
        for rank,all_checks in plan.items():
            retained = {i for p in all_checks for i in p}
            for start,schedule in [('full',all_checks),('cold',cold_start(all_checks,directory.robots,visits))]:
                init = compile_round(records,edges,schedule,visits)
                jobs[cut,rank,start] = retained,schedule,init
    loops = supports(edges,{k:values[2][1] for k,values in jobs.items()},visits,frames)
    rows = {}
    for key,(retained,order,init) in jobs.items():
        base = first(loops[key]['uncertain'],edges,order)
        rows[key] = decision(directory,retained,order,init,edges,base,read,records,witness,
                             sizes,key[-1]=='cold')
    return edges,rows

def grade(frames,edges,decisions,folder,grid,cuts,original):
    labels = e7.td.truth(folder,frames)
    def accurate(q,t):
        a,b = frames[q]['id'],frames[t]['id']
        gt = np.linalg.inv(labels[b]['T_world_camera']) @ labels[a]['T_world_camera']
        return e7.old.grade(e7.old.error(grid[a,b]['T_target_source'],gt))

    grades = [sum(accurate(*p) for p in covers(edges,i)) for i in range(len(edges))]
    result = [{} for _ in cuts]
    for (cut,rank,start),(choices,costs) in decisions.items():
        kept = cuts[cut]['kept']
        real = sum(1<<LINKS.index(tuple(l)) for l in kept)
        outcomes = {}
        for arm in ARMS:
            picks = choices[arm]
            right,wrong = e7.outcome(edges,picks.values(),grades)
            if set(picks)!={edges[i].link for i in picks.values()} or right & ~real:
                raise ValueError('Impossible decision')
            if arm=='loop':
                if start=='full' and [right,wrong]!=original['scores'][cut][rank+'/coherent/uncertain'][-2:]:
                    raise ValueError('E7 mismatch')
            if not choices['loop'].items()<=picks.items():
                raise ValueError('Changed original pick')
            outcomes[arm] = [right,wrong,*costs[arm]]
        result[cut][rank+'/'+start] = outcomes
    return result

def run(folder,plans,banks,audit,out,stage):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    here = Path(__file__).parent
    files = [here/(stem+'.py') for stem in ('terminal_active','terminal_active_witness',
                                            'terminal_active_replay')]
    inputs = e7.provenance(folder)
    reference = json.loads(e7.REFERENCE.read_bytes())
    if reference['inputs']!=inputs:
        raise ValueError('Different inputs from E6')
    orders = e7.schedules(plans,inputs,reference)
    reports = [json.loads((E7/name).read_bytes()) for name in ('replay.json','audit0.json','audit1.json')]
    for baseline in reports:
        if baseline['cuts']!=reference['cuts']:
            raise ValueError('Different cuts')
        for k,digest in baseline['code'].items():
            f = {'replay.json': e7.REFERENCE,'plans.json': plans,'truth.json':folder/'truth.json'}.get(k,here/k)
            if e7.sha(f)!=digest:
                raise ValueError('Missing source or changed reference: '+k)
    for k,digest in reference['code'].items():
        if k.endswith('.py') and e7.sha(here/k)!=digest:
            raise ValueError('Changed E6 code')
    source = {f.name:e7.sha(f) for f in files}
    frames = e7.td.load(folder)
    grid = e7.old.read_grid(folder,frames)
    dino = similarity([f['global_descriptor'] for f in frames])
    color = material_score(frames,dino)
    sizes = [len(_encode_evidence(f)) for f in frames]
    witness = Witness(frames)
    draws = []
    for report in reports:
        for original in report['draws']:
            scale,seed = original['scale'],original['seed']
            if stage=='dev' and not (scale==1 and seed<10):
                continue
            path = (banks if seed<10 else audit)/f'bank-{scale}-{seed}.json'
            if e7.sha(path)!=original['blind_sha']:
                raise ValueError('Blind bank mismatch')

            bank = json.loads(path.read_bytes())
            shifted = e7.drift(frames,seed,scale)
            edges,decisions = blind(shifted,bank['records'],orders,grid,dino,color,sizes,witness)
            scores = grade(frames,edges,decisions,folder,grid,reference['cuts'],original)
            draws.append(dict(scale=scale,seed=seed,scores=scores))
            print(scale,seed,'scored',flush=True)

    if inputs!=e7.provenance(folder) or any(source[f.name]!=e7.sha(f) for f in files):
        raise ValueError('Inputs changed')
    record = dict(code=source,cuts=reference['cuts'],links=LINKS,fields=FIELDS,draws=draws)
    with out.open('x') as stream:
        json.dump(record,stream,allow_nan=False,separators=(',',':'))
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','plans','banks','audit','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--stage',choices=['dev','all'],default='all')
    run(**vars(parser.parse_args()))

"""E7. Blind comparison of separated loops against the frozen E6 receipts.

Never use planned meetings, truth, corruption scale or score to admit a link.
Reranking, two-fit checks and scene filters are common to all arms.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import cv2
import numpy as np

import terminal_motion_plans
import terminal_sparse as old
from terminal_sparse_bank import CASES, drift, provenance, sha, td

REFERENCE = Path(__file__).resolve().parents[1]/'baselines/object-guided-sparse-20261215/replay.json'
GATES = ('apart','camera','flat','uncertain','wide','long')
ORIGINAL = ('raw','scene','depth','union')


def exclusive(ids, edges, visits):
    """Exploratory veto: does one visit plausibly match two places on its peer?

    Use a bipartite graph per rover pair, with visits from local distance
    only. Require mutual uniqueness before checking loops. Multiple verified
    views of a place are not rivals. Do not let a bridge between locations
    silently vote as one place, or compare the IDs of different rovers.
    """
    peers = defaultdict(set)
    locations = {}
    for i in ids:
        e = edges[i]
        a,b,c,d = [visits[k] for k in e.frames]
        if (a,b)!=(c,d):
            continue
        x,y = (e.source,a,e.target),(e.target,b,e.source)
        locations[i] = x,y
        peers[x].add(y)
        peers[y].add(x)
    return {i for i,(x,y) in locations.items() if len(peers[x])==len(peers[y])==1}


def screens(ready,edges,visits):
    """Diagnostic: do not let an earlier rejection hide a rival or conflict.

    Apply only to scheduled two-fit certificates, never neighbours retrieved
    with help from labels. 'coherent' vetoes a local encounter if any of
    its otherwise compatible two-fit proposals failed a context test. This
    is intentionally conservative: bad matches may also veto good ones.
    """
    def endpoints(i):
        return tuple(sorted((visits[edges[i].frames[2]],visits[edges[i].frames[3]])))
    raw,kept = ready['raw'],ready['union']
    failed = {endpoints(i) for i in raw-kept}
    coherent = {i for i in kept if endpoints(i) not in failed}
    rival = exclusive(raw,edges,visits) & kept
    return dict(exclusive=exclusive(kept,edges,visits),rival=rival,
                coherent=coherent,both=coherent & rival)


def choices(frames, records, plans):
    from terminal_uncertain_cycles import supports
    rover = [td.FLEET.index(f['robot_id']) for f in frames]
    edges = [old.Edge.decode(old.Edge(rover[ids[2]],rover[ids[3]],tuple(ids),np.asarray(T)).packet())
             for ids,T,_ in records]
    visits = old.clusters(frames)
    masks = {}
    for i,orders in enumerate(plans):
        for rank,order in orders.items():
            ready = old.filter_records(records,order)
            for guard,ids in {**ready,**screens(ready,edges,visits)}.items():
                masks[i,rank,guard] = ids
    keep = supports(edges,masks,visits,frames)
    if keep.keys()!=masks.keys():
        raise ValueError('Different cuts')
    decisions = []
    for (i,rank,g),rules in keep.items():
        if rules.keys()!=set(GATES):
            raise ValueError('Different gate inventory')
        for gate,ids in rules.items():
            if not ids.issubset(masks[i,rank,g]):
                raise ValueError('Unsourced candidate')
            picks = old.earliest(ids,edges,plans[i][rank])
            decisions.append((i,rank,g,gate,ids,picks))
    return edges,decisions


def schedules(file,identity,ref):
    data = json.loads(file.read_bytes())
    if data['source']!=sha(Path(terminal_motion_plans.__file__)) or data['inputs']!=identity:
        raise ValueError('Different ranking source or survey')
    plans = []
    for plan in data['plans']:
        jobs = plan.pop('order')
        plans.append({rank:{tuple(pair):j for j,pair in enumerate(seq)} for rank,seq in jobs.items()})
        if set(jobs)!={'image','range'} or any(len(m)!=plan['checks'] for m in plans[-1].values()):
            raise ValueError('Different budget')
    if data['plans']!=ref['cuts']:
        raise ValueError('Different E6 design')
    return plans


def outcome(edges, picks, grades):
    # One bit per unordered pair, including pairs that did not actually meet.
    right = wrong = 0
    for i in picks:
        bit = 1 << old.LINKS.index(edges[i].link)
        if bit & (right|wrong):
            raise ValueError('Duplicate choice')
        if grades[i]==2:
            right |= bit
        else:
            wrong |= bit
    return right,wrong


def score(edges,decisions,frames,grid,folder,ref,original):
    labels = td.truth(folder,frames)
    def grade(q,t):
        a,b = frames[q]['id'],frames[t]['id']
        gt = np.linalg.inv(labels[b]['T_world_camera']) @ labels[a]['T_world_camera']
        return int(old.grade(old.error(grid[a,b]['T_target_source'],gt)))
    grades = [grade(*e.frames[:2])+grade(*e.frames[2:]) for e in edges]
    result = [dict() for _ in ref['cuts']]
    for i,rank,g,gate,ids,picks in decisions:
        contacts = [tuple(x) for x in ref['cuts'][i]['kept']]
        row = old.judge(ids,edges,grades,contacts)
        correct,wrong = outcome(edges,picks,grades)
        key = f'{rank}/{g}/{gate}'
        if original is not None and gate=='apart' and g in ORIGINAL:
            if row+[correct.bit_count()]!=original['scores'][i][key]:
                raise ValueError('E6 reproduction failed: '+str(i)+' '+key)
        result[i][key] = row+[correct,wrong]
    return result


def run(folder,banks,plans,out,audit=None):
    if out.exists():
        raise FileExistsError(out)
    cv2.setNumThreads(1)
    here = Path(__file__).parent
    files = [REFERENCE, plans, folder/'truth.json', Path(__file__)]
    files += [here/f'terminal_{name}.py' for name in ('uncertain_cycles','uncertainty','motion_plans')]
    def hashes():
        return {p.name:sha(p) for p in files}
    start = hashes()
    identity = provenance(folder)
    reference = json.loads(REFERENCE.read_bytes())
    if reference['inputs']!=identity or reference['fields']!=list(old.FIELDS):
        raise ValueError('Wrong E6 baseline')
    for name,value in reference['code'].items():
        if name.endswith('.py') and sha(here/name)!=value:
            raise ValueError('Changed E6 source: '+name)
    if start['truth.json']!=reference['code']['truth.json']:
        raise ValueError('Changed evaluation truth')
    frames = td.load(folder)
    grid = old.read_grid(folder,frames)
    orders = schedules(plans,identity,reference)
    draws = []
    cases = CASES if audit is None else [(1,k) for k in range(10+audit,20,2)]
    for n,(scale,seed) in enumerate(cases):
        original = reference['draws'][n] if audit is None else None
        path = banks/f'bank-{scale}-{seed}.json'
        if audit is not None:
            from terminal_sparse_bank import freeze
            result = freeze(frames, grid, scale, seed)
            with path.open('x') as stream:
                json.dump(dict(inputs=identity, **result), stream, allow_nan=False)
        receipt = sha(path)
        bank = json.loads(path.read_bytes())
        if ((original is not None and receipt!=original['blind_sha']) or bank['inputs']!=identity or
                (bank['scale'],bank['seed'])!=(scale,seed)):
            raise ValueError('Different blind evidence')
        edges,decisions = choices(drift(frames,seed,scale),bank['records'],orders)
        results = score(edges,decisions,frames,grid,folder,reference,original)
        draws.append(dict(scale=scale,seed=seed,blind_sha=receipt,scores=results))
        print(scale,seed,'scored',flush=True)
    if start!=hashes() or identity!=provenance(folder):
        raise ValueError('Changed inputs')
    record = dict(code=start,cuts=reference['cuts'],links=old.LINKS,
                  fields=old.FIELDS[:-1]+('correct_mask','wrong_mask'),draws=draws)
    with out.open('x') as stream:
        json.dump(record,stream,allow_nan=False,separators=(',',':'))
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('folder','banks','plans','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--audit', type=int, choices=(0,1),
                        help='Generate and score fresh 1x seeds 10–19, even or odd, in a new bank directory')
    run(**vars(parser.parse_args()))

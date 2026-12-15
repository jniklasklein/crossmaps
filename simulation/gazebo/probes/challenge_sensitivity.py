"""Delete one exposure as positive evidence. Keep the veto and ranking fixed."""
import argparse
from functools import lru_cache
import json
from pathlib import Path

from challenge_replay import bind, e9, e8, ev, sparse, thaw, revise, encode
from challenge_fallback import isolated, contradiction
from challenge_joint import joint


def audit(frames, bank, expected):
    order,records,edges,veto,poses = thaw(frames,bank)
    visits = sparse.clusters(frames)
    singles = isolated(visits,[f['robot_id'] for f in frames])
    revised,_ = revise(frames,records,poses,veto)
    _,coherent = e8.compile_round(revised,edges,order,visits)
    raw = sparse.filter_records(records,order)['raw']
    history = ev.MajorityHistory(frames)

    @lru_cache(None)
    def positive(pair):
        q,t = pair
        return history._edge(frames[q]['id'],frames[t]['id'],poses[pair])

    @lru_cache(None)
    def material(pair):
        q,t = pair
        return contradiction(frames[q],frames[t],poses[pair])

    def select(exclude):
        candidates = [i for i in coherent if exclude not in edges[i].frames]
        _,picked,stats = joint(frames,poses,edges,order,candidates,singles,positive,material)
        return sorted(picked.values()),stats

    primary,_ = select(None)
    if not primary or primary != sorted(tuple(map(tuple,v['pairs'])) for v in expected):
        raise ValueError('Different starting proof')
    cases = []
    for frame in sorted({i for side in primary for p in side for i in p}):
        other,stats = select(frame)
        cases.append(dict(removed=frame, remaining=other, diagnostics=stats))
    seeds = []
    for seed in range(8):
        trial = dict(seed=seed)
        for name,ids,signal,veto_fn in [('geometry',raw,lambda _:True,lambda _:False),
                                       ('guards',coherent,lambda _:True,material),
                                       ('layout',coherent,positive,material)]:
            _,picks,stats = joint(frames,poses,edges,order,ids,singles,signal,veto_fn,seed=seed)
            trial[name] = dict(picks=sorted(picks.values()),stats=stats)
        seeds.append(trial)
    return dict(cases=cases,unchanged=len(frames)-len(cases),permutations=seeds)


def run(folder,cache,report,out):
    saved = json.loads(report.read_bytes())
    summary = {}
    base = Path(__file__).resolve().parents[1]/'baselines/object-guided-transfer-20261215'
    for k in ('room0','room1'):
        packet = json.loads((base/k/'replay.json').read_bytes())
        frames,_ = e9.survey(bind(folder/k,packet))
        bank = json.loads((cache/(k+'-cache.json')).read_bytes())
        original = saved['cases'][k]
        if (bank['code'] != e9.policy() or bank['binding'] != original['binding'] or
                original['fits'] != {'correct':len(bank['poses'])}):
            raise ValueError('Check grades separately for new inputs')
        with ev.worker_settings(len(frames)):
            summary[k] = audit(frames,bank,original['results']['full']['revised']['picks']['robust'])
        print(k,[s['removed'] for s in summary[k]['cases'] if not s['remaining']],flush=True)
    with out.open('x') as stream:
        stream.write(encode(summary)+'\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('folder','cache','report','out'):
        parser.add_argument(key,type=Path)
    run(**vars(parser.parse_args()))

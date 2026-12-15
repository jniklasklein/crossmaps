"""E11 single-place controls from the archived E5 terminal and E2/E4 Annex.

Enumerate every pair of independent visits, not just known aliases or hits.
Only scheduled checks in 'order' are offered to decision arms. A complete
measurement bank is available for separate diagnostics. No room ID is a key.
"""
import argparse
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import s3e_replay as e9
import annex_context_history as ah
import terminal_data as td
from s3e_replay import ev


def _index(frames):
    keys = {f['id']:i for i,f in enumerate(frames)}
    if len(keys) != len(frames):
        raise ValueError('Repeated camera key')
    return keys


def _order(frames):
    keys = _index(frames)
    return {(keys[q],keys[t]):n for n,(q,t) in enumerate(ev.jobs(frames))}


def load(folder):
    """E5 wide feature survey and all pairs; no reference read here."""
    frames = [dict(f,epoch=0) for f in td.load(folder)]
    if not all(f['surfaces'] for f in frames):
        raise ValueError('Expected E5 wide features on every capture')
    ids = _index(frames)
    return frames, {(ids[q],ids[t]):v for (q,t),v in ev.read_grid(folder,frames).items()}


def reference(folder, frames):
    return {key:v['T_world_camera'] for key,v in td.truth(folder,frames).items()}


def cases(frames, grid):
    """Use only the two visits for local ranking, chronology and context."""
    visits = defaultdict(list)
    for i,k in enumerate(e9.sparse.clusters(frames)):
        visits[k].append(i)
    for (a,u),(b,v) in combinations(visits.items(),2):
        if frames[a]['robot_id'] == frames[b]['robot_id']:
            continue
        indices = sorted(u+v)
        views = [frames[i] for i in indices]
        bank = {(q,t):grid[i,j] for q,i in enumerate(indices)
                for t,j in enumerate(indices[:q]) if frames[i]['robot_id']!=frames[j]['robot_id']}
        yield f'terminal-{a:03d}-{b:03d}',views,bank,_order(views)


def _annex_inputs(folder):
    held = (folder/'context_transfer.json').is_file()
    module = ah.transfer if held else ah.original
    prior = folder/('context_transfer.json' if held else 'context1.json')
    # Reuse the E4 reader's capture, feature, code and cache provenance checks.
    _,_,raw,queries,peers,labels = ah.inputs(prior,module,ah.hashes(prior,module))
    return module,raw,queries,peers,labels


def _remaining(raw, queries, peers):
    jobs = {(a['id'],b['id']) for a in queries for b in peers}
    if not raw.keys() <= jobs:
        raise ValueError('Unexpected Annex camera pair')
    return sorted(jobs - raw.keys())


def supplement(folder, cache, workers=4):
    """Compute only E2 cross pairs absent from its original shortlist union."""
    if cache.exists():
        raise FileExistsError(cache)
    module,raw,queries,peers,_ = _annex_inputs(folder)
    jobs = _remaining(raw,queries,peers)
    if not jobs:
        raise ValueError('The Annex cache is already exhaustive')
    frames = peers+queries
    ids = _index(frames)
    frozen = module.sources(folder)
    with ev.worker_settings(len(frames)):
        bank = e9.verify(frames,[(ids[q],ids[t]) for q,t in jobs],workers)
    if frozen!=module.sources(folder):
        raise ValueError('Changed Annex inputs')
    rows = [[q,t,ev.plain(bank[ids[q],ids[t]])] for q,t in jobs]
    payload = dict(identity=frozen,rows=rows,sha256=ah.original.digest(rows))
    with cache.open('x') as out:
        json.dump(payload,out,allow_nan=False,separators=(',',':'))
    print(len(jobs),'additional Annex measurements',flush=True)


def annex_cases(folder, cache=None):
    """One existing B archive at a time followed by A, as in E4 history."""
    module,raw,queries,peers,labels = _annex_inputs(folder)
    missing = _remaining(raw,queries,peers)
    if missing:
        if cache is None:
            raise ValueError('Generate additional Annex measurements with supplement()')
        extra = json.loads(cache.read_bytes())
        raw.update(ah.original.parse_cache(extra,module.sources(folder),missing))
    archives = defaultdict(list)
    for p in peers:
        archives[p['block']].append(p)
    if len({q['block'] for q in queries})!=1:
        raise ValueError('Expected one Annex query block')
    series = 'held' if module is ah.transfer else 'survey'
    for k,bank in enumerate(archives.values()):
        # Preserve acquisition stamps within each stream. Only list order
        # and arrival_s define synthetic receipt chronology (all B before A).
        frames = [dict(f,arrival_s=float(i),epoch=0) for i,f in enumerate(bank+queries)]
        if len(set(e9.sparse.clusters(frames)))!=2:
            raise ValueError('Expected one local neighborhood per camera stream')
        grid = {(i,j):raw[q['id'],t['id']] for i,q in enumerate(queries,len(bank))
                for j,t in enumerate(bank)}
        ref = {f['id']:labels[f['id']]['T_world_camera'] for f in frames}
        yield f'annex-{series}-{k:02d}',frames,grid,_order(frames),ref


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('cache',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    supplement(**vars(parser.parse_args()))

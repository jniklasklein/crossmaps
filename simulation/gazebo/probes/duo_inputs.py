"""E12: form only two-agent surveys, before building any loop decisions."""
from itertools import combinations
import json
from pathlib import Path

import challenge_aliases as aliases
import challenge_twins as twin
from challenge_replay import grade, bind, references
from s3e_replay import ev, FLEET, survey, verify

BASE = Path(__file__).resolve().parents[1]/'baselines/object-guided-transfer-20261215'


def pairs(folder, workers):
    for scene in ('room0','room1'):
        saved = BASE/scene
        packet = json.loads((saved/'replay.json').read_bytes())
        frames = bind(folder/scene,packet)
        expected = {(packet['order'][q],packet['order'][t]):row['ok']
                    for row in packet['fits'] for q,t in [row['pair']]}
        for robots in combinations(FLEET[:3],2):
            views,_ = survey([f for f in frames if f['robot_id'] in robots])
            order = aliases._order(views)
            with ev.worker_settings(len(views)):
                grid = verify(views,order,workers)
            if any(expected[views[q]['id'],views[t]['id']] != fit['ok']
                   for (q,t),fit in grid.items()):
                raise ValueError('Different outcomes on E10 inputs')
            def labels(saved=saved,scene=scene):
                manifest = json.loads((saved/'adapter.json').read_bytes())
                return dict(references(folder/scene,manifest))['reference']
            yield scene+'-'+''.join(r[-1] for r in robots),views,grid,order,labels,grade


def cases(group,folder,cache,workers):
    if group=='aria':
        yield from pairs(folder,workers)
    elif group=='twins':
        for name,views,grid,order,ref in twin.cases(folder,workers):
            yield name,views,grid,order,lambda ref=ref:ref,twin.grade
    elif group=='terminal':
        frames,grid = aliases.load(folder)
        ref = aliases.reference(folder,frames)
        for name,views,sub,order in aliases.cases(frames,grid):
            yield name,views,sub,order,lambda ref=ref:ref,grade
    elif group=='annex':
        for name,views,sub,order,ref in aliases.annex_cases(folder,cache):
            yield name,views,sub,order,lambda ref=ref:ref,grade
    else:
        raise ValueError(group)

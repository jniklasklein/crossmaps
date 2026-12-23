"""Causal shadow observation of the existing within-site held-pair test at bootstrap."""
import argparse
from itertools import combinations
import json
from pathlib import Path
from unittest.mock import patch
from encounter_repair_trial import sha
from encounter_twin_negative import SOURCE
from collab_backend import Backend
from collab_config import load_config
from collab_encounters import _oriented, _paths, _rgbd_agrees, _site_cycle
from collab_geometry import pose_delta
from preassign_shared import predict


class Enough(Exception):
    pass


def observe(source, inputs, config, twin):
    cfg=load_config(config)['backend']
    if cfg['shadow_mode'] or cfg.get('encounter_local_constraints'):raise ValueError('Require original stock acceptance')
    states=[];distinct=set();found={}
    original=Backend.ingest
    def ingest(b,obs):
        retval=original(b,obs)
        if len(b.robots)!=2:return retval
        loops={k:e for k,e in b.constraints.items() if e['kind']=='loop'}
        active=[e for e in loops.values() if e['active']]
        if not active:return retval
        # A prospective positive test needs measured pairs. No future edge or
        # label is available here, even when the offline file includes one.
        signature=(frozenset(loops),frozenset(e['id'] for e in active))
        if signature in distinct:return retval
        distinct.add(signature)
        paths=_paths(b,set(b.robots.values())); first=not states
        detail=[]
        if first:
            for a,c in combinations(active,2):
                x,y,n=_oriented(b.keyframes,a,b.reference_session);u,v,m=_oriented(b.keyframes,c,b.reference_session)
                detail.append(dict(edges=[a['id'],c['id']],disjoint_frames=x['id']!=u['id'] and y['id']!=v['id'],
                    independent_view=b._distinct_views(x,u) or b._distinct_views(y,v),translation_m=
                    [pose_delta(f['T_local_camera'],g['T_local_camera'])[0] for f,g in [(x,u),(y,v)]],
                    dense_individually=[bool(_rgbd_agrees(x,y,n)),bool(_rgbd_agrees(u,v,m))]))
        for label,pool in [('active',active),('verified_at_time',list(loops.values()))]:
            if label in found:continue
            for edge in active:
                pair=_site_cycle(b,edge,pool,paths)
                if pair:
                    found[label]=dict(stamp_ns=obs['stamp_ns'],witness_ids=pair);break
        if first or len(found)==2:
            states.append(dict(stamp_ns=obs['stamp_ns'],active=[e['id'] for e in active],available_loops=len(loops),
                          passes_by_now=sorted(found),first_pairs=detail))
        if len(found)==2:raise Enough
        return retval
    try:
        with patch.object(Backend,'ingest',ingest):
            if twin:
                old=Backend.replay(source/'evidence')
                b=Backend(config=cfg)
                for f in sorted(old.keyframes.values(),key=lambda f:(f['stamp_ns'],f['robot_id'],f['id'])):
                    b.ingest({k:f[k] for k in SOURCE if k in f})
            else:
                m=json.loads((source/'manifest.json').read_bytes())
                predict(source,{'robots':m['robots']},inputs,cfg)
    except Enough:pass
    return dict(schema=1,source=source.name,stock_config_sha256=sha(config),
        scope='Shadow: post-ingest sensor-only inspection, no estimator changes. Stop once both tests can first pass. Latency uses original simulation capture timestamps.',
        snapshots=states,first_pass=found)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('source','config','out'):p.add_argument(k,type=Path)
    mode=p.add_mutually_exclusive_group(required=True);mode.add_argument('--twin',action='store_true');mode.add_argument('--inputs',type=Path)
    a=p.parse_args()
    d=observe(a.source,a.inputs,a.config,a.twin)
    with a.out.open('x') as out:json.dump(d,out,indent=2,allow_nan=False);out.write('\n')

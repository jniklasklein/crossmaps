"""Paired fixed-capture footprint test. No images or predictions written to disk."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from replay_part_links import load_inputs, score_arm
from replay_part_groups import fresh_backend, graph
from score_entities import load_cohort
from region_footprints import region_footprints


def evaluate(path):
    b, frames, ids=load_inputs(path)
    t=time.perf_counter()
    obs={f['id']:region_footprints(f) for f in frames}
    feature_ms=1000*(time.perf_counter()-t)/len(frames)
    arms={}
    for mode in ('baseline','replace','augment'):
        arm=fresh_backend(b); arm.config=dict(arm.config,entity_view_diversity=True)
        arm.keyframes={}
        for f in frames:
            ss=[]
            for s in f['surfaces']:
                p=obs[f['id']].get(str(s['local_id']))
                if p is not None and mode!='baseline':
                    s=dict(s,points_camera=p if mode=='replace' else np.vstack([p,s['points_camera']]))
                ss.append(s)
            arm.keyframes[f['id']]=dict(f,surfaces=ss)
        start=time.perf_counter(); arm._update_entities()
        arms[mode]=dict(elapsed_s=time.perf_counter()-start,snapshot=graph(arm,path.name,mode))
    cohort=load_cohort(path,physical_surfaces=True)
    results={}
    for mode,data in arms.items():
        row=score_arm(cohort,ids,data)
        results[mode]={k:row[k] for k in ('accepted','pending')}
    return dict(run=path.name,feature_ms=round(feature_ms,2),captures=len(frames),
                footprints=sum(len(s) for s in obs.values()),arms=results)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('sim',type=Path,nargs='+')
    for run in p.parse_args().sim:print(json.dumps(evaluate(run)),flush=True)

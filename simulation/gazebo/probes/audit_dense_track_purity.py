"""Read-only retrospective audit of every local mask on each confirmed edge.

The matching score deliberately records the two *actual* witness pairs. This
complementary audit asks if other masks in those reversible tracks contain a
different known object. Truth is loaded only after the prediction-to-track
lookup has been frozen; it cannot move, promote, deduplicate or repair an edge.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from unittest.mock import patch

import replay_dense_links as estimator
from score_dense_links import judge_cache
from score_entities import BACKGROUND


def lookup_members(tracks,predictions):
    owners={}
    for t in tracks:
        for o in t:
            key=(o.fid,o.sid)
            if key in owners:raise ValueError('Observation belongs to multiple tracks')
            owners[key]=t
    rows=[]
    for p in predictions:
        if p['state']!='confirmed':continue
        expanded=[]
        for m in p['members']:
            tracks_used=[owners[(w['frame_id'],w['obs_id'])] for w in m['witnesses']]
            if not tracks_used or not all(t is tracks_used[0] for t in tracks_used):
                raise ValueError('A predicted endpoint does not map back to one source track')
            if any(o.robot!=m['robot_id'] for o in tracks_used[0]):
                raise ValueError('Observation source changed')
            expanded.append([(o.fid,o.sid) for o in tracks_used[0]])
        rows.append((p['id'],expanded))
    return rows


def audit(rows,annotated):
    counts=Counter();detail=[]
    for pid,ends in rows:
        states=[]
        for obs in ends:
            table=Counter(annotated[o]['truth'] for o in obs)
            obj={k:v for k,v in table.items() if k not in (None,BACKGROUND)}
            votes=table.most_common()
            majority=next((key for key,n in votes if key is not None and n>=.7*len(obs)),None)
            states.append(dict(observations=len(obs),distinct_objects=len(obj),majority=majority,
                               neighbor_spill=any(annotated[k]['neighbor_spill'] for k in obs),
                               labeled=dict(sorted(((str(k),v) for k,v in table.items())))))
        agree=states[0]['majority'] is not None and states[0]['majority']==states[1]['majority']
        same_object=agree and states[0]['majority']!=BACKGROUND
        if same_object:counts['same_object_majority']+=1
        if any(v['distinct_objects']>=2 for v in states):counts['neighbor_object_anywhere_on_track']+=1
        if any(v['neighbor_spill'] for v in states):counts['minor_neighbor_pixels_anywhere_on_track']+=1
        clean=same_object and all(v['distinct_objects']==1 and not v['neighbor_spill'] for v in states)
        detail.append(dict(id=pid,same_object=bool(same_object),clean=bool(clean),ends=states))
    labels={v['ends'][0]['majority'] for v in detail if v['same_object']}
    clean_targets={v['ends'][0]['majority'] for v in detail if v['clean']}
    return dict(confirmed=len(rows),counts=dict(counts),unique_same=len(labels),
                unique_clean=len(clean_targets),edges=detail)


def run(sim,cache,predfile):
    raw=json.loads(predfile.read_bytes())
    if raw['run_id']!=sim.name:raise ValueError('Prediction/run mismatch')
    inventory=[]
    def collect(tracks):
        inventory.extend(lookup_members(tracks,raw['predictions']))
        return []
    with patch.object(estimator,'match_tracks',side_effect=collect):
        estimator.replay(sim,cache)
    ann,_,_=judge_cache(cache,sim)
    return dict(run_id=sim.name,**audit(inventory,ann))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--predictions',required=True,type=Path)
    p.add_argument('--cache-root',type=Path,default=Path('/private/tmp/crossmaps-dense-observations-v1'))
    p.add_argument('--output',required=True,type=Path)
    args=p.parse_args();out=run(args.run,args.cache_root,args.predictions)
    args.output.write_text(json.dumps(out,allow_nan=False,indent=2)+'\n')
    print({k:v for k,v in out.items() if k!='edges'})

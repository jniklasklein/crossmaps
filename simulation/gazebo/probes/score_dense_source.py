"""Fixed-capture RGB-D region -> real local IDs experiment; independent truth afterward."""
import argparse
from pathlib import Path
import json
import time

from replay_part_links import augment_baseline, load_inputs, score_arm, snapshot_for_parts
from replay_part_groups import graph
from score_entities import load_cohort, uid
from bound_region_candidates import source_regions,region_certificates


def experiment(d):
    b,frames,ids=load_inputs(d)
    b.config=dict(b.config,entity_view_diversity=True); b._update_entities()
    base=graph(b,d.name,'baseline')
    start=time.perf_counter()
    rows=[];poses={};ff={}
    for f in frames:
        sub=b.submaps[f['submap_id']]
        if not sub['aligned']:continue
        poses[f['id']]=sub['T_world_submap']@f['T_submap_camera']; ff[f['id']]=f
        rows.extend(source_regions(f))
    region_ms=1000*(time.perf_counter()-start)/len(frames); t=time.perf_counter()
    links=region_certificates(rows,poses,ff,b._distinct_views);runtime=time.perf_counter()-t
    edges=[]
    for c in links:
        a,bb=c['left'],c['right']
        mids=[uid('entity',m[0],m[1],m[3]) for m in (a,bb)]
        order=[int(mids[0]>mids[1]),int(mids[0]<=mids[1])]
        edge=dict(id=uid('entity_link',*sorted(mids)),members=sorted(mids),state='accepted',active=True,
                  compatible_current=True,alignment_valid=True,dino=c['rank'],
                  witnesses=[k for p in c['pairs'] for k in p['frames']],
                  witness_parts=[dict(frames=[p['frames'][i] for i in order],local_ids=[p['parts'][i][0] for i in order]) for p in c['pairs']])
        edges.append(edge)
    part=snapshot_for_parts(d.name,'dense_source',edges,frames,ids)
    combined=snapshot_for_parts(d.name,'additive',augment_baseline(base,part),frames,ids)
    cohort=load_cohort(d,physical_surfaces=True)
    def score(s):
        return score_arm(cohort,ids,dict(snapshot=s,elapsed_s=runtime))
    a,c,p=map(score,(base,combined,part))
    return dict(run=d.name,rows=len(rows),tracks=len({(r['session'],r['eid']) for r in rows}),region_ms=round(region_ms,1),
                match_s=round(runtime,2),new_certificate_count=len(links),baseline=a['accepted'],combined=c['accepted'],
                certificates=[(l['truth'],l['parent_class']) for l in p['links']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sim',type=Path,nargs='+')
    for run in p.parse_args().sim:print(json.dumps(experiment(run)),flush=True)

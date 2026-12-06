"""A/B the actual registered-held-view backend on identical frozen measurements.

This scores actual canonical IDs, not the number of emitted proposals. The
estimator never receives the simulator labels. No recording/registry writes.
"""
import argparse
import gc
import json
from pathlib import Path
import time

from replay_part_links import load_inputs
from replay_part_groups import graph
from score_local_segmentation import replay_sources
from score_rendezvous_registration import terminal_backend, targets_and_duplicates
from score_entities import load_cohort, score_cohort
from score_recorded_shared_ids import summarize


def compare(d):
    b,frames,_=load_inputs(d)
    ids={f['id'] for f in frames}
    if any(c['kind']=='loop' and not {c['source_frame'],c['target_frame']}<=ids for c in b.constraints.values()):
        return dict(run=d.name,excluded='Post-terminal loop evidence; cannot reconstruct a causal terminal graph')
    if any(str(s.get('entity_id')).startswith(('floor:','mask:part:')) for f in frames for s in f['surfaces']):
        raise ValueError('Expected frozen captures from before the supplemental local trackers')
    fs=replay_sources(frames,{'floor','boundaries','compact'})
    predictions={}
    for name in ('control','registered'):
        arm=terminal_backend(b,fs,dict(b.config,structural_floor=True,compact_part_links=True,
            rendezvous_registration=True,object_rgbd_certificates=True,registered_held_view=name=='registered'))
        arm._optimize();start=time.perf_counter();arm._update_entities()
        seconds=time.perf_counter()-start
        specials=[{'id':link['id'],'members':link['members'],'held_member':link['held_member'],
                   'direct_factor':link['direct_factor'],'capture_examples':link['capture_examples']}
                  for link in arm.entity_links.values() if link.get('active') and link.get('compatible_current')
                  and link.get('confirmation_method')=='registered_held_view']
        predictions[name]=graph(arm,d.name,name),dict(arm.inferred_memberships),specials,seconds
        del arm
    co=load_cohort(d,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in fs})
    outputs={}
    for name,(snap,ids,links,seconds) in predictions.items():
        s=summarize(co,snap,ids,True)
        j=score_cohort(co,entity_ids=ids,identity_snapshot=snap)['collaborative']
        audit,_=targets_and_duplicates(j,snap,s,[],co,ids)
        judge={r['link']:r for r in j['link_results']}
        for link in links:
            row=judge.get(link['id'],{})
            link.update(outcome=row.get('outcome'),truth=row.get('truth'))
        outputs[name]=dict(furnishings=s['furnishings'],wrong=s['wrong_links'],mixed=s['mixed_endpoint_links'],
            unscored=s['unscored_links'],duplicates=audit['excess_confirmed_ids'],effective=s['effective_links'],
            held_links=links,terminal_identity_update_s=round(seconds,3))
    return dict(run=d.name,captures=len(fs),results=outputs)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',type=Path,nargs='+');p.add_argument('--output',type=Path);a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Choose a fresh path outside recordings')
    results=[]
    for path in a.runs:
        results.append(compare(path.resolve()));gc.collect()
        print(json.dumps(results[-1],allow_nan=False),flush=True)
    if a.output:
        with a.output.open('x') as f:json.dump(results,f,allow_nan=False,indent=2);f.write('\n')

"""Joint graph ablation on one recording; evaluation-only truth, no simulator restart."""
import argparse
from contextlib import nullcontext
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

from replay_part_links import load_inputs
from replay_part_groups import graph
from score_local_segmentation import replay_sources
from score_rendezvous_registration import terminal_backend, targets_and_duplicates, camera_table
from score_entities import load_cohort, score_cohort
from score_recorded_shared_ids import summarize
from collab_compact_links import compact_certificates
from collab_shared_projection import projection_from_keyframe,render_shared_projection_with_ids
from collab_patch_reacquisition import ReacquiringCompactPartTracks


def run(d,small=False):
    b,frames,_=load_inputs(d)
    if any(str(s.get('entity_id')).startswith(('floor:','mask:part:')) for f in frames for s in f['surfaces']):
        raise ValueError('Expected raw recording without previous compact/floor intervention')
    # The retained frame cohort, poses and route are kept fixed across arms.
    # Replay the sources twice because the local treatment changes ownership.
    report={}
    for recovery in (False,True):
        fs=replay_sources(frames,{'boundaries','compact','floor'},compact_tracker=ReacquiringCompactPartTracks if recovery else None)
        results={}
        choices=[(False,False),(True,False)]+([(True,True)] if recovery and small else [])
        for held,tiny in choices:
            arm=terminal_backend(b,fs,dict(b.config,structural_floor=True,compact_part_links=True,
                object_rgbd_certificates=True,rendezvous_registration=True,registered_held_view=held))
            ctx=patch('collab_compact_links.compact_certificates',
                      lambda *args,**kw:compact_certificates(*args,**kw,small_measured_parts=True)) if tiny else nullcontext()
            with ctx:arm._optimize();arm._update_entities()
            tag=('reacquired' if recovery else 'standard')+(' + registered' if held else '')+(' + small' if tiny else '')
            snap=graph(arm,d.name,tag)
            table=camera_table(arm)
            camera={}
            for r in table:
                f=max((f for f in fs if f['robot_id']==r),key=lambda f:f['stamp_ns'])
                _,shown,truncated=render_shared_projection_with_ids(projection_from_keyframe(f,0.),table[r])
                camera[r]=dict(frame=f['id'],shared_ids=shown,truncated=truncated)
            results[tag]=snap,dict(arm.inferred_memberships),camera
            del arm
        co=load_cohort(d,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in fs})
        for name,(snap,ids,camera) in results.items():
            s=summarize(co,snap,ids,True)
            j=score_cohort(co,entity_ids=ids,identity_snapshot=snap)['collaborative']
            target=[k for k in j['shared_visible_names'] if k.startswith(('tile_atrium/terracotta_','architecture/floor/'))]
            audit,_=targets_and_duplicates(j,snap,s,target,co,ids)
            targets={n:v['correct'] for n,v in audit['targets'].items()}
            visible=set.intersection(*(set(v['shared_ids']) for v in camera.values())) if len(camera)==2 else set()
            report[name]=dict(furnishings=s['furnishings'],wrong=s['wrong_links'],mixed=s['mixed_endpoint_links'],
                unscored=s['unscored_links'],duplicates=audit['excess_confirmed_ids'],effective=s['effective_links'],
                correctly_linked={r['truth'][0]:True for r in j['link_results'] if r['outcome']=='correct'},
                terminal_targets=targets,camera=camera,targets_in_both_final_feeds=[n for n,v in targets.items() if visible.intersection(v)])
    return dict(run=d.name,captures=len(frames),frame_hash=hashlib.sha256('\n'.join(sorted(f['id'] for f in frames)).encode()).hexdigest(),arms=report)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path,nargs='+')
    p.add_argument('--small',action='store_true',help='also trial smaller measured extent for explicit compact parts')
    p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists() or '.runtime' in a.output.resolve().parts:p.error('use a new output path outside recordings')
    out=[]
    for d in a.runs:
        rec=run(d.resolve(),a.small);out.append(rec)
        print(rec['run'],{k:v['furnishings'] for k,v in rec['arms'].items()},flush=True)
    with a.output.open('x') as f:json.dump(out,f,allow_nan=False,indent=2);f.write('\n')

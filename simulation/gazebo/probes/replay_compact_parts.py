"""Run the causal compact-foreground observation head on retained RGB-D only.

Keep the original native and mask surfaces, and their frozen DINO descriptors.
Use the normal locally cached DINO model for new parts. Offline matching has
no access to Gazebo truths; surface ownership is scored afterwards.
"""
from collections import defaultdict,Counter
import argparse,json,time
from pathlib import Path
from replay_part_links import load_inputs
from replay_part_groups import graph
from score_rendezvous_registration import terminal_backend
from score_recorded_shared_ids import summarize
from score_entities import BACKGROUND,classify,load_cohort
from collab_compact_parts import CompactPartTracks,compact_support
from part_cues import load_dense_dino


def augment(frames,*,transform=None):
    """The transform, if supplied, may edit original local boundaries only."""
    tracks=defaultdict(CompactPartTracks);node=load_dense_dino();out=[]
    for f in frames:
        rgb=f['rgb'];dense=node.encode(rgb[:,:,::-1].copy())
        base=transform(f) if transform else f['surfaces']
        ss,_=tracks[f['source_id']].observe(stamp_ns=f['stamp_ns'],bgr=rgb,depth=f['depth'],K=f['K'],
            T_local_camera=f['T_local_camera'],dense=dense,existing_surfaces=base)
        for s in ss:s['points_camera']=compact_support(s['points_camera'])
        out.append(dict(f,surfaces=[*base,*ss]))
    return out


def run(d):
    tic=time.perf_counter();b,frames,_=load_inputs(d);new=augment(frames)
    added=sum(len(g['surfaces'])-len(f['surfaces']) for f,g in zip(frames,new))
    import sys
    print(f'Dense descriptors and compact tracking: {len(new)} frames, {added} repeated patches in {time.perf_counter()-tic:.1f}s',file=sys.stderr,flush=True)
    results={}
    for cap in (b.config['max_entities'],):
        for name,ff in (('baseline',frames),('linker_only',frames),('compact',new)):
            a=terminal_backend(b,ff,dict(b.config,object_rgbd_certificates=True,rendezvous_registration=True,
                                        compact_part_links=name!='baseline',max_entities=cap))
            a._optimize();a._update_entities()
            snap=graph(a,d.name,name)
            co=load_cohort(d,physical_surfaces=True,include_point_votes=True,
                           predicted_surfaces={f['id']:f['surfaces'] for f in ff})
            result=summarize(co,snap,a.inferred_memberships,True)
            owner=defaultdict(lambda:defaultdict(Counter));totals=Counter()
            for row in co['rows']:
                if not str(row['raw_eid']).startswith('mask:part:'):continue
                r=row['robot'];uid=row['session'],row['raw_eid']
                votes,n=co['point_votes'][row['frame'],row['raw_sid']]
                owner[r][uid].update(votes);totals[r,uid]+=n
            pure={r:{name for uid,v in vals.items() for name,kind in [classify(v,totals[r,uid])]
                     if kind=='object' and name!=BACKGROUND and not name.startswith('architecture/')}
                  for r,vals in owner.items()}
            result['compact_jointly_owned']=sorted(set.intersection(*pure.values()) if len(pure)>1 else [])
            results[name+str(cap)]=result
            print(name,cap,result['furnishings'],result['wrong_links'],result['mixed_endpoint_links'],
                  'potential',result['compact_jointly_owned'],flush=True,file=sys.stderr)
    return dict(run=d.name,new_surface_observations=added,finite_capture_count=len(new),results=results)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    print(json.dumps(run(p.parse_args().run),indent=2,allow_nan=False))

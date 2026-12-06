"""Frozen measured-wall parent replay. Gazebo grades after local and peer IDs freeze.

Use the retained corrected maze poses and the same signed optical-depth rays.
Does NOT change recorded maps or import an existing entity registry.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse,json,time
import numpy as np

from replay_part_links import load_inputs
from score_rendezvous_registration import terminal_backend
from score_entities import BACKGROUND,uid,surface_votes,classify,load_cohort
from object_truth import ObjectTruth
from collab_wall_tracks import SourceWallTracks,wall_certificates
from collab_membership import retained_surfaces
from collab_part_appearance import retained_support


def run(path,full=False,pixels=False):
    src,frames,_=load_inputs(path)
    if full:
        from score_local_segmentation import replay_sources
        frames=replay_sources(frames,{'boundaries','floor','compact'})
    arm=terminal_backend(src,frames,dict(src.config,rendezvous_registration=True,registered_held_view=full,
                        structural_floor=full,compact_part_links=full,object_rgbd_certificates=full,structural_walls=False))
    arm._optimize()
    from replay_part_groups import graph
    if full:
        arm._update_entities()
        baseline=graph(arm,path.name,'control');base_ids=dict(arm.inferred_memberships)
    sources=defaultdict(SourceWallTracks); entities={}; timings=[]; local={}
    for f in sorted(arm.keyframes.values(),key=lambda f:(f['stamp_ns'],f['id'])):
        chain=(f.get('pose_quality') or {}).get('capture_chain') or {}
        t=time.monotonic(); ss,_=sources[f['source_id']].observe(f['depth'],f['K'],f['T_local_camera'],
                    f['stamp_ns'],f.get('T_camera_base'),chain.get('base_frame'))
        timings.append(time.monotonic()-t);local[f['id']]=ss
        for s in ss:s['points_camera']=retained_support(s['points_camera'])
        f['surfaces']=retained_surfaces([*f['surfaces'],*ss])
        for s in ss:
            rid,sid,e=f['robot_id'],f['session_id'],s['entity_id']
            k=uid('entity',rid,sid,e)
            entities[k]=dict(robot_id=rid,session_id=sid,local_id=e)
    t=time.monotonic();links=wall_certificates(arm,entities);match_s=time.monotonic()-t
    # Translate B's full registered map without changing its own scene,
    # depth, or cross-source optical measurements. No persistent changes.
    damaged={}
    moved=[s for s in arm.submaps.values() if arm.keyframes[s['keyframe_ids'][0]]['robot_id']=='rover_b']
    for shift in (.4,2.):
        for sm in moved:sm['T_world_submap'][0,3]+=shift
        try:damaged[str(shift)]=len(wall_certificates(arm,entities))
        finally:
            for sm in moved:sm['T_world_submap'][0,3]-=shift
    paired={}
    if full:
        from score_recorded_shared_ids import summarize
        from score_rendezvous_registration import targets_and_duplicates
        from score_entities import score_cohort
        arm=terminal_backend(src,list(arm.keyframes.values()),dict(arm.config,structural_walls=True))
        arm._optimize()
        arm._update_entities();snap=graph(arm,path.name,'with_walls')
        co=load_cohort(path,physical_surfaces=True,include_point_votes=True,
                       predicted_surfaces={f['id']:f['surfaces'] for f in arm.keyframes.values()})
        for mode,ss,ids in [('control',baseline,base_ids),('walls',snap,arm.inferred_memberships)]:
            scores=summarize(co,ss,ids,True)
            coll=score_cohort(co,entity_ids=ids,identity_snapshot=ss)['collaborative']
            aud,_=targets_and_duplicates(coll,ss,scores,[],co,ids)
            paired[mode]=dict(furnishings=scores['furnishings'],architecture=scores['architecture'],
                wrong=scores['wrong_links'],mixed=scores['mixed_endpoint_links'],unscored=scores['unscored_links'],
                duplicates=aud['excess_confirmed_ids'],effective=scores['effective_links'])
    # First access to the physical scene/instance arrays in this replay.
    gt=json.loads((path/'probe-keyframe-truth.json').read_bytes())['frames']
    world=ObjectTruth.from_sdf(path/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    votes=defaultdict(Counter);known=defaultdict(Counter);allvis=defaultdict(set)
    for f in arm.keyframes.values():
        label=world.label(f['depth'],f['K'],np.asarray(gt[f['id']]['T_world_camera']),stride=4)
        inds,areas=np.unique(label[label>0],return_counts=True)
        for index,count in zip(inds,areas):
            if count>=25:allvis[f['robot_id']].add(world.instances[int(index)])
        for s in local[f['id']]:
            k=uid('entity',f['robot_id'],f['session_id'],s['entity_id'])
            counts=surface_votes(s['points_camera'],f['depth'],f['K'],label,world.instances,4)
            name=classify(counts,len(s['points_camera']))[0]
            if name:votes[k][name]+=1
            known[k].update(counts)
    result=[];recovered=Counter(); totals=Counter()
    for l in links:
        k1,k2=l['members'];members=[]
        for k in (k1,k2):
            hist=votes[k];maj=hist.most_common(1)
            name=maj[0][0] if maj and maj[0][1]>=.70*sum(hist.values()) else None
            members.append(dict(**entities[k],majority=name,classified_captures=dict(hist),
                                known_points=dict(known[k].most_common(4))))
        a,b=[r['majority'] for r in members]
        if a is None or b is None or BACKGROUND in (a,b):outcome='unscored'
        elif a!=b:outcome='wrong'
        elif not a.startswith('architecture/wall/'):outcome='nonwall'
        else:outcome='wall';recovered[a]+=1
        totals[outcome]+=1;result.append(dict(outcome=outcome,members=members))
    projection=Counter()
    if pixels:
        # Measure the actual archived RGB-D overlay, not just precision on the
        # 180 sampled points. Freeze target by independently graded owner majority.
        from collab_shared_projection import projection_from_keyframe,_label_styles
        from score_rendezvous_registration import camera_table
        table=camera_table(arm) if full else defaultdict(dict);gid_to_name={}
        for i,(l,row) in enumerate(zip(links,result)):
            if full:
                a,b=(entities[k] for k in l['members'])
                gid=table[a['robot_id']].get(a['local_id'])
                if gid is None or gid!=table[b['robot_id']].get(b['local_id']):continue
            else:gid=f'{i+1:020x}'
            gid_to_name[gid]=row['members'][0]['majority'] if row['outcome']=='wall' else None
            for k in l['members']:
                e=entities[k];table[e['robot_id']][e['local_id']]=gid
        for f in arm.keyframes.values():
            raster=projection_from_keyframe(f,0.)
            if raster is None:continue
            _,cc,_,styles=_label_styles(raster,table[f['robot_id']]);cc=cc[::4,::4]
            label=world.label(f['depth'],f['K'],np.asarray(gt[f['id']]['T_world_camera']),stride=4)
            walls={k:n for k,n in world.instances.items() if n.startswith('architecture/wall/')}
            projection['visible_wall_pixels']+=int(np.isin(label,list(walls)).sum())
            for j,style in enumerate(styles):
                if not style or style[2] not in gid_to_name:continue
                m=cc==j;name=gid_to_name[style[2]]
                if not m.any():continue
                correct=sum(int((m&(label==k)).sum()) for k,n in walls.items() if n==name)
                known=int((m&(label>=0)).sum()); projection['correct_instance']+=correct
                projection['wrong_known']+=known-correct
                projection['void']+=int((m&(label<0)).sum())
                projection['known_furnishing_intrusions']+=int((m & np.isin(label,[
                    k for k,n in world.instances.items() if not n.startswith('architecture/')])).sum())
    joint_walls=sorted(n for n in set.intersection(*allvis.values()) if n.startswith('architecture/wall/'))
    funnel={}
    for name in joint_walls:
        by_source={r:[] for r in allvis}
        for u,hist in votes.items():
            # Count repeatable *owned* measured surfaces, not merely a wall
            # visible somewhere in a depth image. One owner contributes at most
            # one patch per capture (the local tracker already enforces that).
            if hist[name] and hist[name]>=.7*sum(hist.values()):
                by_source[entities[u]['robot_id']].append(hist[name])
        funnel[name]=dict(owned_views_per_track={r:sorted(n,reverse=True) for r,n in by_source.items()},
                          recovered=name in recovered)
    return dict(run=path.name,frames=len(frames),owners=len(entities),source_rows=sum(map(len,local.values())),
        links=len(links),results=totals,strict_distinct_walls=len(recovered),recovered=recovered,
        joint_wall_names=joint_walls,source_coverage_funnel=funnel,
        duplicates=sum(n-1 for n in recovered.values()),source_ms_p50_p95=(1000*np.percentile(timings,[50,95])).round(1).tolist(),
        matcher_ms=round(1000*match_s),details=result,shifted_world_x_m=damaged,integrated_graph=paired,
        archived_wall_pixel_check=projection,projection_scope='all_current_canonical_ids' if full else 'wall_head_only')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--output',type=Path);p.add_argument('--full-graph',action='store_true')
    p.add_argument('--pixels',action='store_true');a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Choose a fresh path outside recordings')
    result=run(a.run.resolve(),a.full_graph,a.pixels);s=json.dumps(result,indent=2,allow_nan=False)
    if a.output:
        with a.output.open('x') as f:f.write(s+'\n')
    print(json.dumps({k:v for k,v in result.items() if k not in ('details','joint_wall_names')},indent=2))

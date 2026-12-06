"""Does a reversible, two-part source parent actually find a peer owner?

Src/cloud inputs use only the visible measured samples, not the occluder, convex
hull, model of the pot, or any simulator labels. An offline terminal diagnostic.
"""
from collections import defaultdict,Counter
from itertools import combinations
from unittest.mock import patch
import argparse
import json
from pathlib import Path
import cv2
import numpy as np

from replay_part_links import load_inputs
from collab_backend import identifier
from collab_compact_links import _candidate, _match
from collab_object_certificates import _observation
from collab_part_appearance import capture_dino
from part_cues import load_dense_dino
from pot_boundary_route import route_occlusion_parents
from replay_part_groups import graph
from score_entities import load_cohort,score_cohort
from score_local_segmentation import replay_sources
from score_rendezvous_registration import terminal_backend,targets_and_duplicates
from score_recorded_shared_ids import summarize
from occlusion_peer_visibility import visible_match


def add_parents(fs, parents):
    frames={f['id']:dict(f,surfaces=list(f['surfaces'])) for f in fs}
    info={}; bank=defaultdict(list)
    for p in parents:
        # An additional evidence-only parent; both original child IDs and
        # their complete recorded measurements remain unchanged.
        eid='mask:part:parent:'+identifier('occluded',p['source_id'],*p['children'])
        for w in p['witnesses']:
            bank[w['frame']].append((p,eid,w))
        info[eid]={k:p[k] for k in ('source_id','robot','session_id','seed','children')}
    if bank:model=load_dense_dino()
    for fid,rows in bank.items():
        f=frames[fid];K=f['K'];dense=model.encode(cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB))
        for p,eid,w in rows:
            assert f['source_id']==p['source_id']
            xy=np.unique(np.vstack([w['uv'][k] for k in p['children']]),axis=0)
            z=f['depth'][xy[:,1],xy[:,0]]
            pts=np.column_stack(((xy[:,0]-K[0,2])*z/K[0,0],(xy[:,1]-K[1,2])*z/K[1,1],z)).astype('float32')
            d=capture_dino(dense,pts,K)
            if d is None or len(pts)<8:continue
            f['surfaces'].append(dict(local_id=eid.replace('mask:','maskseg:',1),entity_id=eid,clip=None,
                points_camera=pts,quality=.87,dino=d,capture_dino=d,observation_support='current_mask_depth'))
    return list(frames.values()),info


def shortlist(arm,parents):
    ent=arm._entity_evidence(); measures=defaultdict(list);report={}
    for k,e in ent.items():
        for fid in e['frames']:
            f=arm.keyframes[fid];sm=arm.submaps[f['submap_id']]
            rows=[s for s in f['surfaces'] if s['entity_id']==e['local_id']]
            o=_observation(f,k,rows,sm['T_world_submap']@f['T_submap_camera'],min_extent=.045)
            if o is not None and o['extent']<=.70:
                o['tone']=np.median(o['cols'],axis=0);measures[k].append(o)
    for k,e in ent.items():
        if e['local_id'] not in parents:continue
        options=[]
        for j,peer in ent.items():
            if peer['robot_id']==e['robot_id'] or peer['feature_space_id']!=e['feature_space_id']:continue
            pairs=[(x,y) for x in measures[k] for y in measures[j]]
            dist=min((np.linalg.norm(x['center']-y['center']) for x,y in pairs),default=999)
            if dist>.35:continue
            plausible=[(x,y) for x,y in pairs if _candidate(x,y)]
            ws=[w for x,y in plausible if (w:=_match(x,y))]
            visibility=[w for x,y in pairs if (w:=visible_match(x,y))]
            independent=any(all(x!=y for x,y in zip(i['frames'],j['frames'])) and
                any(arm._distinct_views(arm.keyframes[x],arm.keyframes[y]) for x,y in zip(i['frames'],j['frames']))
                for i,j in combinations(visibility,2))
            options.append(dict(peer=peer['local_id'],distance_m=round(float(dist),3),
                near_views=len(plausible),matches=len(ws),best=max((round(w['score'],3) for w in ws),default=None),
                source_seqs=sorted({x['frame']['seq'] for x,_ in pairs}),peer_seqs=sorted({y['frame']['seq'] for _,y in pairs}),
                visible_witnesses=visibility,distinct_bilateral_witness=independent))
        report[e['local_id']]=dict(**parents[e['local_id']],measured_views=len(measures[k]),
                                   peers=sorted(options,key=lambda o:(-len(o['visible_witnesses']),-o['matches'],o['distance_m']))[:6])
    return report


def experiment(d,asymmetric=False,dispute=False,recorded_surfaces=False):
    b,original,_=load_inputs(d)
    from collab_patch_reacquisition import ReacquiringCompactPartTracks
    if recorded_surfaces:
        if not any(str(s.get('entity_id')).startswith('mask:part:') for f in original for s in f['surfaces']):
            raise ValueError('No recorded compact-part observations for this comparison')
        fs=original  # Retain the real frontend IDs; do not run the trackers twice.
    else:
        fs=replay_sources(original,{'floor','boundaries','compact'},compact_tracker=ReacquiringCompactPartTracks)
    ps=route_occlusion_parents(fs,b._distinct_views)['parents']
    extra,parents=add_parents(fs,ps)
    preds={}
    review=defaultdict(list);links={};events=[]
    arms=[('base',fs),('parents',extra)]+([('visible_peer',extra)] if asymmetric or dispute else [])
    if dispute:
        from occlusion_owner_conflicts import withheld_native
        narrowed,events=withheld_native(extra,ps,b._distinct_views)
        eventkeys={(v['frame'],v['sid']) for v in events}
        densemodel=load_dense_dino() if eventkeys else None
        for f in narrowed:
            changed=[s for s in f['surfaces'] if (f['id'],s['local_id']) in eventkeys and s.get('capture_dino') is not None]
            if changed:
                dense=densemodel.encode(cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB))
                for s in changed:s['capture_dino']=capture_dino(dense,s['points_camera'],f['K'])
        arms.append(('disputed_ownership',narrowed))
    for tag,rows in arms:
        arm=terminal_backend(b,rows,dict(b.config,rendezvous_registration=True,structural_floor=True,
                object_rgbd_certificates=True,compact_part_links=True,registered_held_view=True))
        arm._optimize()
        if tag in ('visible_peer','disputed_ownership'):
            from collab_registered_links import registered_certificates
            from occlusion_peer_visibility import certified_parent_edges
            def with_peer(backend,entities,occupied):
                previous=registered_certificates(backend,entities,occupied)
                yield from previous
                used=set(occupied)|{k for row in previous for k in row['members']}
                yield from certified_parent_edges(backend,entities,used,parents,review[tag])
            with patch('collab_registered_links.registered_certificates',with_peer):arm._update_entities()
            links[tag]=[e['id'] for e in arm.entity_links.values() if e.get('confirmation_method')=='experimental_occluded_parent'
                   and e.get('compatible_current') and e.get('active')]
        else:arm._update_entities()
        preds[tag]=(rows,graph(arm,d.name,tag),dict(arm.inferred_memberships))
        if tag=='parents':analysis=shortlist(arm,parents)
        del arm
    scores={}
    for tag,(rows,snap,ids) in preds.items():
        co=load_cohort(d,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in rows})
        s=summarize(co,snap,ids,True);j=score_cohort(co,entity_ids=ids,identity_snapshot=snap)['collaborative']
        targets=[k for k in j['shared_visible_names'] if k.startswith('tile_atrium/terracotta_')]
        audit,_=targets_and_duplicates(j,snap,s,targets,co,ids)
        scores[tag]=dict(furnishings=s['furnishings'],wrong=s['wrong_links'],mixed=s['mixed_endpoint_links'],
            unscored=s['unscored_links'],duplicates=audit['excess_confirmed_ids'],
            targets={n:v['correct'] for n,v in audit['targets'].items()},
            scored_additions=[v for v in j['link_results'] if v['link'] in links.get(tag,())])
    withheld=defaultdict(Counter)
    if events:
        from object_truth import ObjectTruth
        from score_entities import surface_votes
        scene=ObjectTruth.from_sdf(d/'world/crossmaps_lab.sdf',physical_surfaces=True)
        truth=json.loads((d/'probe-keyframe-truth.json').read_bytes())['frames'];byid={f['id']:f for f in fs};labels={}
        for ev in events:
            f=byid[ev['frame']]
            if f['id'] not in labels:
                labels[f['id']]=scene.label(f['depth'],f['K'],np.asarray(truth[f['id']]['T_world_camera']),stride=4)
            votes=surface_votes(ev['points'],f['depth'],f['K'],labels[f['id']],scene.instances,4)
            withheld[f['robot_id']+':'+str(ev['owner'])].update(votes)
    return dict(run=d.name,source_observations='recorded' if recorded_surfaces else 'regenerated',
                local_parents=analysis,scores=scores,visible_peer_review=review,
                withheld_known_votes=withheld,withheld_total=sum(len(v['points']) for v in events))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--asymmetric',action='store_true')
    p.add_argument('--dispute',action='store_true',help='also withhold appearance- and depth-contested native samples for an A/B')
    p.add_argument('--recorded-surfaces',action='store_true',help='Use original observations when the recording already includes compact tracks')
    a=p.parse_args()
    if a.output.exists() or '.runtime' in a.output.resolve().parts:p.error('choose a fresh report path outside recordings')
    r=experiment(a.run.resolve(),a.asymmetric,a.dispute,a.recorded_surfaces)
    with a.output.open('x') as f:json.dump(r,f,indent=2,allow_nan=False);f.write('\n')
    print({k:v['furnishings']['recovered'] for k,v in r['scores'].items()})

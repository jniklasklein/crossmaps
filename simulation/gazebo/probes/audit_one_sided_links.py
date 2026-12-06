"""Offline control only: can an exact RGB-D loop support a single held view?

Predictions never see scored poses or object IDs. Keep all effective production
links. Use the directly measured camera-to-camera transform for the first
witness; require a different, moved original view on the other rover to agree
in the normal registered map. Pose support is not a second object observation
on the held side. Never persist or feed these hypotheses to the backend.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import cv2
import numpy as np

from score_local_segmentation import replay_sources
from replay_part_groups import graph
from replay_part_links import load_inputs
from score_rendezvous_registration import terminal_backend, targets_and_duplicates
from score_recorded_shared_ids import summarize
from score_entities import score_cohort,load_cohort,uid
from collab_compact_links import _candidate,_match
from collab_object_certificates import _observation


def propose(arm,snap):
    ent=arm._entity_evidence()
    occupied={m['id'] for g in snap['global_entities'] if len(g['members'])>1 for m in g['members']}
    by_frame=defaultdict(list); by_uid=defaultdict(list); occupied_clouds=defaultdict(list)
    for key,e in ent.items():
        if key in occupied:
            p=e['points']
            if len(p):occupied_clouds[e['robot_id']].append((p.min(0),p.max(0),np.ascontiguousarray(p,np.float32)))
            continue
        if e['local_id'].startswith('floor:'):continue
        for fid in e['frames'][:5]:
            f=arm.keyframes[fid];sub=arm.submaps[f['submap_id']]
            if not sub['aligned'] or arm.robots[f['robot_id']]!=f['source_id']:continue
            ss=[s for s in f['surfaces'] if s['entity_id']==e['local_id'] and s['quality']>=.3]
            o=_observation(f,key,ss,sub['T_world_submap']@f['T_submap_camera'])
            if o and o['extent']<=.70:
                o['tone']=np.median(o['cols'],axis=0);o['ss']=ss;by_uid[key].append(o);by_frame[fid].append(o)

    def covered(k):
        for o in by_uid[k]:
            for lo,hi,p in occupied_clouds[ent[k]['robot_id']]:
                if np.linalg.norm(np.maximum(0,np.maximum(lo,o['min'])-np.minimum(hi,o['max'])))>.04:continue
                ds=cv2.batchDistance(o['pts'],p,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
                if np.mean(ds<.04**2)>=.47:return True
        return False

    veto={k for k in by_uid if covered(k)}
    exact=[]; stats=defaultdict(int); attempts=0
    def strong(w):
        return w and w['overlap']>=.58 and max(w['coverages'])>=.70 and min(w['hits'])>=9 and w['dino']>=.81
    for edge in arm.constraints.values():
        if not (edge['kind']=='loop' and edge.get('active') and edge.get('state')=='accepted'
                and edge.get('corroborations',0)>=2 and edge.get('T_targetcamera_sourcecamera') is not None):continue
        fa,fb=edge['source_frame'],edge['target_frame']
        if arm.keyframes[fa]['robot_id']==arm.keyframes[fb]['robot_id']:continue
        stats['exact_accepted_corroborated_loops']+=1
        for a in by_frame[fa]:
            for b in by_frame[fb]:
                ka,kb=a['uid'],b['uid']
                if ka in veto or kb in veto or ent[ka]['feature_space_id']!=ent[kb]['feature_space_id']:continue
                if not any(ent[k]['local_id'].startswith('mask:') for k in (ka,kb)):continue
                if not _candidate(a,b):continue
                # Require the EXACT direct factor, not just participation of
                # these captures in separately accepted constraints.
                direct=_observation(a['frame'],ka,a['ss'],b['pose']@edge['T_targetcamera_sourcecamera'])
                if direct is None:continue
                direct['tone']=np.median(direct['cols'],axis=0)
                if not _candidate(direct,b):continue
                attempts+=2
                if attempts>1400:return [],dict(stats,abstained_budget=True)
                w=_match(a,b);wd=_match(direct,b)
                if strong(w) and strong(wd):
                    exact.append((a,b,min(w['score'],wd['score'])))
    stats['strong_registered_owner_pairs']=len({tuple(sorted((a['uid'],b['uid']))) for a,b,_ in exact})
    support={};rivals=defaultdict(dict)
    # A repeated local alias of an already occupied area or a partially
    # supported rival at the held camera may veto a claim, never establish it.
    for a,b,score in exact:
        pair=tuple(sorted((a['uid'],b['uid'])))
        for k in pair:rivals[k][pair]=max(rivals[k].get(pair,0),score)
        for fixed,first in ((a,b),(b,a)):
            if len(by_uid[fixed['uid']])!=1:continue  # exact single usable source capture
            for other in by_uid[first['uid']]:
                if not arm._distinct_views(first['frame'],other['frame']) or not _candidate(fixed,other):continue
                attempts+=1
                if attempts>1400:return [],dict(stats,abstained_budget=True)
                w=_match(fixed,other)
                if strong(w):support[pair]=max(support.get(pair,0),min(score,w['score']))
    stats['moved_view_supported_pairs']=len(support)
    # A nearby *different* owner does not need a loop of its own to veto a
    # winner. Compare every plausible rival in the peer source/profile; if
    # the complete ambiguity set does not fit the budget, abstain.
    for pair in support:
        for k in pair:
            for rk,rows in by_uid.items():
                if (rk in pair or rk in veto or ent[rk]['robot_id']==ent[k]['robot_id'] or
                    ent[rk]['feature_space_id']!=ent[k]['feature_space_id']):continue
                competitor=tuple(sorted((k,rk)))
                for o in by_uid[k]:
                    for r in rows:
                        if not _candidate(o,r):continue
                        attempts+=1
                        if attempts>1400:return [],dict(stats,abstained_budget=True)
                        w=_match(o,r)
                        if w:rivals[k][competitor]=max(rivals[k].get(competitor,0),w['score'])
    winners=[]
    for pair,score in sorted(support.items(),key=lambda r:(-r[1],r[0])):
        if any(score-max((s for p,s in rivals[k].items() if p!=pair),default=0)<.10 for k in pair):continue
        if any(covered(k) or k in occupied for k in pair):continue
        winners.append(pair);occupied.update(pair)
        for k in pair:
            p=ent[k]['points'];occupied_clouds[ent[k]['robot_id']].append((p.min(0),p.max(0),np.ascontiguousarray(p,np.float32)))
    return winners,dict(stats,attempts=attempts)


def run(d):
    b,original,_=load_inputs(d); fs=replay_sources(original,{'floor','compact','boundaries'})
    arm=terminal_backend(b,fs,dict(b.config,structural_floor=True,object_rgbd_certificates=True,
                                    rendezvous_registration=True,compact_part_links=True))
    arm._optimize();arm._update_entities(); base=graph(arm,d.name,'baseline')
    extra,stats=propose(arm,base)
    snap=dict(base,global_entities=list(base['global_entities']),entity_links=list(base['entity_links']))
    entities=arm._entity_evidence();claimed={k for pair in extra for k in pair}
    snap['global_entities']=[g for g in snap['global_entities'] if not (len(g['members'])==1 and g['members'][0]['id'] in claimed)]
    for pair in extra:
        snap['entity_links'].append(dict(id=uid('offline-held',*pair),members=pair,state='accepted',active=True,
                                         compatible_current=True,alignment_valid=True))
        snap['global_entities'].append(dict(id=uid('offline-held-group',*pair),members=[
            {field:entities[k][field] for field in ('id','local_id','robot_id','session_id')} for k in pair]))
    co=load_cohort(d,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in fs})
    scores={}
    for label,ss in [('control',base),('held_view',snap)]:
        res=summarize(co,ss,arm.inferred_memberships,True)
        judge=score_cohort(co,entity_ids=arm.inferred_memberships,identity_snapshot=ss)['collaborative']
        audit,_=targets_and_duplicates(judge,ss,res,[],co,arm.inferred_memberships)
        scores[label]=dict(furnishings=res['furnishings'],wrong=res['wrong_links'],unscored=res['unscored_links'],
                           mixed=res['mixed_endpoint_links'],duplicates=audit['excess_confirmed_ids'],effective=res['effective_links'])
    return dict(run=d.name,stats=stats,additional_hypotheses=len(extra),scores=scores)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    print(json.dumps(run(p.parse_args().run.resolve()),indent=2))

"""Can confirmed dense witnesses identify *existing* source-local owners?

Read-only terminal replay. A new pair cannot steal an occupied local ID.
Projected sparse depth evidence must explain the same dense footprint in
multiple original captures of each rover; competing ownership abstains.
Dense correspondence precision is not assumed to equal whole-owner purity.
"""
import argparse
from collections import Counter,defaultdict
from pathlib import Path
import json
import tempfile
import cv2
import numpy as np
from replay_part_links import load_inputs
from replay_part_groups import graph
from replay_dense_observations import generate,STRIDE
from replay_dense_links import replay as dense_predictions
from replay_dense_enclosures import replay as enclose
from replay_structural_entities import replay as plane_predictions
from replay_scene_entities import registered_predictions
from dense_registration_gate import registration_guard
from score_rendezvous_registration import terminal_backend
from score_recorded_shared_ids import summarize
from score_entities import load_cohort,score_cohort,uid


def estimates(run,backend,frames,root):
    objects=root/'objects';planes=root/'planes'
    generate(run,objects);raw=dense_predictions(run,objects)
    planar=plane_predictions(run,planes)
    poses={}
    for f in frames:
        s=backend.submaps[f['submap_id']]
        if not s['aligned']:continue
        rel=f.get('T_submap_camera')
        if rel is None:rel=np.linalg.inv(s['T_local_submap'])@f['T_local_camera']
        poses[f['id']]=s['T_world_submap']@rel
    guard=registration_guard([f for f in frames if f['id'] in poses],poses)
    if not guard['healthy']:return [],objects,False
    parents=enclose(run,objects,raw)
    def load(fid):
        with np.load(objects/run.name/(fid+'.npz'),allow_pickle=False) as o,np.load(planes/run.name/(fid+'.npz'),allow_pickle=False) as p:
            return o['masks'],p['masks']
    pred,_=registered_predictions(parents['predictions'],planar['predictions'],guard,load)
    return [p for p in pred if p['role']=='furnishing' and p['state']=='confirmed'],objects,True


def projected(f,ids):
    grouped=defaultdict(list);depth=f['depth'][::STRIDE,::STRIDE];h,w=depth.shape;K=f['K']
    for s in f['surfaces']:
        eid=ids.get((f['id'],s['local_id']),s['entity_id'])
        if eid is None:continue
        p=s['points_camera'];p=p[np.isfinite(p).all(1)&(p[:,2]>.08)]
        if not len(p):continue
        uv=np.rint((p[:,:2]/p[:,2:]*[K[0,0],K[1,1]]+[K[0,2],K[1,2]])/STRIDE).astype(int)
        ok=((uv>=0)&(uv<[w,h])).all(1);uv=uv[ok];zz=p[ok,2]
        keep=np.abs(depth[uv[:,1],uv[:,0]]-zz)<.022+.005*zz
        xy=uv[keep]
        if len(xy):grouped[uid('entity',f['robot_id'],f['session_id'],str(eid))].extend((xy[:,1]*w+xy[:,0]).tolist())
    return {eid:np.unique(v) for eid,v in grouped.items() if len(v)>=5}


def candidate_votes(mask,owners):
    """Small, exact support voting only; room-wide box fills do not count."""
    h,w=mask.shape
    yy,xx=np.where(mask)
    if len(xx)<12:return [],set()
    x0,x1=max(0,xx.min()-3),min(w,xx.max()+4);y0,y1=max(0,yy.min()-3),min(h,yy.max()+4)
    out=[];near=set();m=mask[y0:y1,x0:x1]
    for eid,idx in owners.items():
        hit=mask.ravel()[idx];n=int(hit.sum()); frac=n/len(idx)
        if n<5 or frac<.30:continue
        hy,hx=np.divmod(idx[hit],w);local=np.ones(m.shape,np.uint8);local[hy-y0,hx-x0]=0
        # Cover actual dense pixels near actual owned depth points; no hulls.
        d=cv2.distanceTransform(local,cv2.DIST_L2,cv2.DIST_MASK_PRECISE)
        cover=float((d[m]<=2.5).mean())
        if n>=6 and cover>=.24 and frac>=.55:near.add(eid)
        if n>=8 and frac>=.80 and cover>=.50:
            out.append((.50*frac+.50*cover,eid))
    return sorted(out,reverse=True),near


def bind(pred,bank,frames,ids,occupied,distinct):
    index={f['id']:f for f in frames};needed=defaultdict(lambda:defaultdict(list)); reports=Counter()
    for p in pred:
        for m in p['members']:
            for w in m['witnesses']:
                fid=w['frame_id'];j=int(w['obs_id'].split(':')[1])
                needed[fid][p['id'],m['robot_id']].append(j)
    winners=defaultdict(lambda:defaultdict(set));plausible=defaultdict(set);candidate_shapes=defaultdict(dict)
    for f in frames:
        fid=f['id']
        if fid not in needed:continue
        owners=projected(f,ids)
        with np.load(bank/(fid+'.npz'),allow_pickle=False) as zz:
            if zz['frame_id'].item()!=fid or zz['stride'].item()!=STRIDE:raise ValueError('Stale unregistered mask bank')
            masks=zz['masks']
        for (pid,r),indices in needed[fid].items():
            if f['robot_id']!=r:raise ValueError('Cross-source witness reuse')
            m=masks[indices].any(0);vv,rr=candidate_votes(m,owners)
            plausible[pid,r].update(rr)
            candidate_shapes[pid][fid]=np.flatnonzero(m)
            if vv and (len(vv)==1 or vv[0][0]-vv[1][0]>=.13):
                winners[pid,r][vv[0][1]].add(fid)
    pairs=defaultdict(list);known_shapes=set();accepted={};funnel=Counter()
    for p in pred:
        pid=p['id']; sides=[];failure=None;changed=False
        repeated=[{e for e,v in winners[pid,m['robot_id']].items() if len(v)>=2} for m in p['members']]
        funnel['one_side_repeated']+=int(any(repeated))
        funnel['both_sides_repeated']+=int(all(repeated))
        funnel['both_one_repeated_owner']+=int(all(len(v)==1 for v in repeated))
        for m in p['members']:
            r=m['robot_id'];vv=winners[pid,r]; rank=sorted([(len(fr),eid) for eid,fr in vv.items()],reverse=True)
            candidates=[eid for n,eid in rank if n>=2]
            if len(candidates)!=1:failure='no_repeated_unique_owner';break
            eid=candidates[0]
            if len(plausible[pid,r]-{eid})>0:failure='competing_local_support';break
            sides.append(eid)
            seen=sorted(vv[eid]);changed|=any(distinct(index[a],index[b]) for i,a in enumerate(seen) for b in seen[i+1:])
        # Even a partial bind to a globally linked patch vetoes overlapping dense candidates below.
        if any(winners[pid,m['robot_id']].keys()&occupied for m in p['members']):known_shapes.add(pid)
        if failure:reports[failure]+=1;continue
        if not changed:reports['unchanged_owner_views']+=1;continue
        if occupied&set(sides):reports['already_occupied']+=1;continue
        pairs[tuple(sorted(sides))].append(pid)
    for pair,pids in pairs.items():
        if any(set(pair)&set(other) and pair!=other for other in pairs):reports['competing_peer_owner']+=1;continue
        # Geometric alias veto: a candidate covering a dense mask already evidenced
        # by an active owner may not mint a second ID. Check original pixels.
        overlaps=False
        for pid in pids:
            for kp in known_shapes:
                for fid in candidate_shapes[pid].keys()&candidate_shapes[kp].keys():
                    a,b=candidate_shapes[pid][fid],candidate_shapes[kp][fid]
                    if len(np.intersect1d(a,b,assume_unique=True))>.50*min(len(a),len(b)):overlaps=True;break
                if overlaps:break
            if overlaps:break
        if overlaps:reports['overlap_existing_global']+=1;continue
        accepted[pair]=pids
    return accepted,reports,funnel


def run(path,root):
    backend,recorded,_=load_inputs(path)
    pred,masks,healthy=estimates(path,backend,recorded,root)
    settings=json.loads((path/'coordinator-config.json').read_bytes())
    if settings['perception'].get('compact_reacquisition'):
        frames=recorded;sample='actual';snap=json.loads((path/'probe-keyframe-truth.json').read_bytes())['identity_snapshot']
        ids={(f,str(s)):e for f,s,e in snap['inferred_memberships']}
    else:
        from score_local_segmentation import replay_sources
        frames=replay_sources(recorded,{'boundaries','floor','compact','reacquisition'})
        arm=terminal_backend(backend,frames,dict(backend.config,rendezvous_registration=True,structural_floor=True,
                  object_rgbd_certificates=True,compact_part_links=True,registered_held_view=True))
        arm._optimize();arm._update_entities();snap=graph(arm,path.name,'combined_furnishing_control')
        ids=dict(arm.inferred_memberships);sample='reconstructed_furnishing_control'
    occupied={m['id'] for g in snap['global_entities'] if len(g['members'])>1 for m in g['members']}
    extra,why,funnel=bind(pred,masks/path.name,frames,ids,occupied,backend._distinct_views)
    oldlinks={tuple(sorted(l['members'])):l for l in snap['entity_links']}
    for pair in list(extra):
        prior=oldlinks.get(pair)
        if prior and not (prior.get('state')=='proposed' and prior.get('alignment_valid') and prior.get('compatible_current')):
            del extra[pair];why['blocked_by_existing_decision']+=1
    replacing={eid for pair in extra for eid in pair}
    added=[];links=[l for l in snap['entity_links'] if tuple(sorted(l['members'])) not in extra];groups=[g for g in snap['global_entities']
        if not (len(g['members'])==1 and g['members'][0]['id'] in replacing)]
    for pair,pids in extra.items():
        eid=oldlinks[pair]['id'] if pair in oldlinks else uid('dense-binding',*pair)
        links.append(dict(id=eid,members=list(pair),state='accepted',active=True,compatible_current=True,alignment_valid=True))
        groups.append(dict(id=eid,members=[dict(id=k) for k in pair]));added.append((eid,pids))
    changed=dict(snap,entity_links=links,global_entities=groups)
    cohort=load_cohort(path,physical_surfaces=True,include_point_votes=True,predicted_surfaces={f['id']:f['surfaces'] for f in frames})
    reports={};judged=[]
    for name,snap2 in [('control',snap),('shadow',changed)]:
        s=summarize(cohort,snap2,ids,True); coll=score_cohort(cohort,entity_ids=ids,identity_snapshot=snap2)['collaborative']
        details={l['link']:l for l in coll['link_results']}
        if name=='shadow':judged=[dict(**details[e],dense_ids=pids) for e,pids in added]
        reports[name]={k:s[k] for k in ('furnishings','effective_links','wrong_links','mixed_endpoint_links','unscored_links')}
    return dict(run=path.name,captures=len(frames),control_sample=sample,guard_healthy=healthy,
                confirmed_dense_furnishing_hypotheses=len(pred),funnel=funnel,vetoes=why,added=judged,results=reports)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Choose fresh path outside recordings')
    cv2.setNumThreads(1)
    with tempfile.TemporaryDirectory(prefix='crossmaps-dense-binding-') as temp:
        result=json.dumps(run(a.run.resolve(),Path(temp)),indent=2,allow_nan=False)
    if a.output:
        with a.output.open('x') as dest:dest.write(result+'\n')
    else:print(result)

"""Non-binding, reversible observed-part correspondences, scored after prediction.

Edges describe only the measured piece of a raw segment. They never change a
source ID, promote a parent, or act as transitive identity relations. The
Nov28 runs repeat the same world; this is exploratory, not a blind benchmark.
"""
import argparse
from collections import Counter,defaultdict
from itertools import combinations
import json
from pathlib import Path
import numpy as np

from replay_part_links import load_inputs,compare_arms
from score_part_contacts import certificate_rays
from collab_geometry import transform
from collab_part_links import distinct
from score_entities import BACKGROUND,POLICY,classify,surface_votes


def patch_edges(parents,by_id):
    """GT-free classification with reciprocal competitors across parent groups."""
    parts=defaultdict(list); scores={}; choices=defaultdict(list)
    for e in parents:
        for w in e['witness_parts']:
            tag=w['feature_space_id']
            a,b=((tag,m,str(s)) for m,s in zip(e['members'],w['local_ids']))
            parts[a,b].append(w)
    for k,rows in parts.items():
        scores[k]=max(w['score'] for w in rows)
        for part in k:
            choices[part].append((scores[k],k))
    clear={}
    for p,r in choices.items():
        r.sort(key=lambda t:(-t[0],t[1]))
        if len(r)==1 or r[0][0]-r[1][0]>=.04:
            clear[p]=r[0][1]
    result=[]
    for endpoints,rows in sorted(parts.items()):
        rows.sort(key=lambda w:(-w['score'],w['frames']))
        cert=rows[:1]
        eligible=[w for w in rows if w['dino']>=.80 and min(w['hits'])>=8 and min(w['coverage'])>=.25
                  and w['residual_m']<=.042 and min(w['extent_m'])>=.04]
        reason='needs_disjoint_support'
        supports=[]
        for x,y in combinations(eligible,2):
            fs=list(zip(x['frames'],y['frames']))
            if (any(a==b for a,b in fs) or not any(distinct(by_id[a],by_id[b]) for a,b in fs)
                    or np.linalg.norm(np.subtract(x['center_world'],y['center_world']))>.12):
                continue
            supports.append((min(x['score'],y['score']),x,y))
        if supports:
            _,x,y=max(supports,key=lambda row:row[0]); cert=[x,y];reason='repeated_patch'
        if any(clear.get(p)!=endpoints for p in endpoints):
            reason='competing_part'
        result.append(dict(state='supported' if reason=='repeated_patch' else 'tentative',reason=reason,
                           endpoints=endpoints,certificate=cert))
    return result


def compact_patch_reviews(frames, part_edges, live_parent_groups, *, scored_edges=None, limit=32):
    """Summarize already-computed part witnesses, never rerun the matcher.

    Pass only the same run's native frames, part_edges from the matcher (not
    augmented pooled edges), and *actual* terminal effective groups. Optional
    external score annotations must match the exact endpoints AND capture pairs.
    With no score supplied, an edge has no oracle_class key, not a fake label.
    """
    by_id={f['id']:f for f in frames}
    supported=[r for r in patch_edges(part_edges,by_id) if r['state']=='supported']
    groups={m['id']:g['id'] for g in live_parent_groups for m in g['members']}
    def key(edge):
        return (tuple(tuple(x) for x in edge['endpoints']),
                tuple(sorted(tuple(w['frames']) for w in edge['certificate'])))
    allowed={'same_object','structure','different','unknown','inconsistent'}
    annotations={key(e):e['contact'] for e in (scored_edges or ())
                 if e.get('state')=='supported' and e.get('contact') in allowed}
    items=[]
    for edge in supported[:max(0,min(32,int(limit)))]:
        frames2=[w['frames'] for w in edge['certificate']]
        members=[]
        for j,(_,parent,sid) in enumerate(edge['endpoints']):
            meta=by_id[frames2[0][j]]
            members.append(dict(robot_id=meta['robot_id'],session_id=meta['session_id'],
                                parent_uid=parent,local_segment_id=sid))
        a,b=(m['parent_uid'] for m in members)
        item=dict(members=members,parents_linked=a in groups and groups[a]==groups.get(b),
                  frame_pairs=[list(p) for p in frames2])
        if key(edge) in annotations:
            item['oracle_class']=annotations[key(edge)]
        items.append(item)
    return dict(supported_count=len(supported),displayed_count=len(items),items=items)


def outcome(a,b):
    if a is None or b is None:return 'unknown'
    if a!=b:return 'different'
    return 'structure' if a==BACKGROUND else 'same_object'


def certificate_label(labels):
    """A supported patch needs consistent votes at EVERY certificate capture pair."""
    classes=[outcome(a,b) for a,b in labels]
    if 'different' in classes:return 'different'
    if 'unknown' in classes:return 'unknown'
    if len({a for a,b in labels})>1:return 'inconsistent'
    return classes[0]


def error_in_truth_space(rays,b,truth):
    """Score the SAME nearest point pairs selected under the estimated poses."""
    estimated=[]; real=[]
    for f,cloud in rays:
        m=b.submaps[f['submap_id']]; rel=f.get('T_submap_camera')
        if rel is None:rel=np.linalg.inv(m['T_local_submap'])@f['T_local_camera']
        estimated.append(transform(cloud,m['T_world_submap']@rel).astype(np.float32))
        real.append(transform(cloud,np.asarray(truth[f['id']]['T_world_camera'])))
    sq=((estimated[0][:,None,:]-estimated[1][None,:,:])**2).sum(axis=2)
    return np.r_[np.linalg.norm(real[0]-real[1][sq.argmin(axis=1)],axis=1),
                 np.linalg.norm(real[1]-real[0][sq.argmin(axis=0)],axis=1)]


def evaluate(folder):
    from object_truth import ObjectTruth
    b,frames,ids=load_inputs(folder); by_id={f['id']:f for f in frames}
    arms=compare_arms(b,frames,ids,folder.name,('baseline','anchor'))
    parents=arms['anchor']['snapshot']['entity_links']
    predictions=patch_edges(parents,by_id)
    active={}
    for arm,row in arms.items():
        groups={m['id']:g['id'] for g in row['snapshot']['global_entities'] for m in g['members']}
        active[arm]={tuple(sorted(e['members'])) for e in row['snapshot']['entity_links']
                     if e['members'][0] in groups and groups.get(e['members'][1])==groups[e['members'][0]]}
    # Only now inspect simulated object identities / capture-time poses.
    gt=json.loads((folder/'probe-keyframe-truth.json').read_bytes()); assert gt['run_id']==folder.name
    truth=gt['frames']; stride=POLICY['stride']
    scene=ObjectTruth.from_sdf(folder/'world'/'crossmaps_lab.sdf')
    cached={}; rows=[]; counts=defaultdict(Counter);counts_full=defaultdict(Counter)
    for edge in predictions:
        pair=tuple(x[1] for x in edge['endpoints'])
        contact=[];full=[];geometry=[];witnesses=[]
        for w in edge['certificate']:
            labels=[];whole=[]
            rays=certificate_rays(w,by_id,b)
            for (f,p),sid in zip(rays,w['local_ids']):
                fid=f['id']
                if fid not in cached:
                    if truth[fid]['robot']!=f['robot_id'] or int(truth[fid]['stamp_ns'])!=f['stamp_ns']:
                        raise ValueError('Mismatched capture-time oracle pose')
                    cached[fid]=scene.label(f['depth'],f['K'],np.asarray(truth[fid]['T_world_camera']),stride=stride)
                [s]=[s for s in f['surfaces'] if str(s['local_id'])==sid]
                for points,target in [(p,labels),(s['points_camera'],whole)]:
                    votes=surface_votes(points,f['depth'],f['K'],cached[fid],scene.instances,stride)
                    label,_=classify(votes,len(points));target.append(label)
            err=error_in_truth_space(rays,b,truth)
            contact.append(labels);full.append(whole)
            geometry.append(np.percentile(err,[50,90]))
            witnesses.append(dict(frames=w['frames'],segments=w['local_ids'],contact_labels=labels,
                                  surface_labels=whole,gt_nearest_contact_error_m=geometry[-1].round(4).tolist()))
        c,cf=certificate_label(contact),certificate_label(full)
        close=all(med<=.10 and p90<=.15 for med,p90 in geometry)
        state=edge['state'];counts[state][c]+=1;counts_full[state][cf]+=1
        rows.append(dict(state=state,reason=edge['reason'],endpoints=edge['endpoints'],contact=c,whole_surface=cf,
                         close_in_truth=bool(close),parent_grouped={a:pair in g for a,g in active.items()},
                         name=contact[0][0] if c=='same_object' else None,certificate=witnesses))
    return dict(run=folder.name,frames=len(frames),nonbinding=True,counts=counts,surface_counts=counts_full,edges=rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path);p.add_argument('--output',type=Path,help='New scoring file only')
    args=p.parse_args(); output=json.dumps([evaluate(f) for f in args.runs],indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x') as f:f.write(output)
    else:print(output,end='')

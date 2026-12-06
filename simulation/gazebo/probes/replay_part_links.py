"""Paired, scoring-only replay of cross-rover instance matching.

Each estimator receives the same captured local IDs, delayed memberships, and
estimated submap poses. Ground-truth geometry labels *predictions*, never part
selection. No historical shared decision or later parked frame is imported.
Compare within run. These fixed-pose terminal replays are not live timings.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
from replay_part_groups import APP, Backend, delayed_memberships, fresh_backend, graph, match_step
from score_entities import BACKGROUND, POLICY, classify, load_cohort, score_cohort, surface_votes, uid


def load_inputs(sim_dir):
    sim_dir=Path(sim_dir).resolve()
    if not re.fullmatch(r'\d{8}-\d{6}-\d+',sim_dir.name):
        raise ValueError('Need an explicit timestamped maze run')
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+sim_dir.name)/'evidence'
    frozen=json.loads((sim_dir/'probe-keyframe-truth.json').read_bytes())
    if frozen['run_id']!=sim_dir.name or not 0<len(frozen['frames'])==frozen['associated']==frozen['retained']<=2048:
        raise ValueError('Expected bounded complete frozen cohort')
    b=Backend.replay(folder)
    if 'estimator_cutoff_sha256' in frozen:
        from collab_replay_cutoff import load_cutoff
        b=load_cutoff(sim_dir,sim_dir.name,frozen['estimator_cutoff_sha256'],
                      {k:b.keyframes[k] for k in frozen['frames']})
    if (b.entity_exclusions or any(v.get('operator_decision') for v in b.entity_links.values()) or
            b.config['shadow_mode'] or any(v.get('kind')=='anchor' for v in b.constraints.values())):
        raise ValueError('Expected automatic alignment, no manual identity choices')
    # Only the ID list in the truth file participates in selecting the cohort.
    frames=sorted((b.keyframes[k] for k in frozen['frames']),
                  key=lambda f:(f.get('received_monotonic',0),f['stamp_ns'],f['robot_id'],f['seq'],f['id']))
    b=fresh_backend(b)
    b.keyframes={f['id']:f for f in frames}
    return b,frames,delayed_memberships(frames)


def assignment_index(frames, ids):
    """Source-scoped owner of every observed segment, including those with no ID."""
    return {(f['id'],str(s['local_id'])):(
            uid('entity',f['robot_id'],f['session_id'],str(entity)) if entity is not None else None)
            for f in frames for s in f['surfaces']
            for entity in (ids.get((f['id'],str(s['local_id'])),s['entity_id']),)}


def snapshot_for_parts(run,mode,edges,frames,ids):
    owners=assignment_index(frames,ids)
    member_sources={owners[(f['id'],str(s['local_id']))]:(f['robot_id'],f['session_id']) for f in frames for s in f['surfaces']}
    groups=[]; assigned=set(); seen=set()
    for e in edges:
        a,b=e['members']
        if (a not in member_sources or b not in member_sources or member_sources[a][0]==member_sources[b][0]
                or e['id'] in seen):
            raise ValueError('Part prediction has unknown/colliding source identity')
        seen.add(e['id'])
        for w in e.get('witness_parts',()):
            f,g=w['frames']; i,j=w['local_ids']
            if (owners.get((f,str(i))),owners.get((g,str(j))))!=(a,b):
                raise ValueError('Witness surfaces do not belong to this edge in the frozen inputs')
        if e.get('active') and e.get('compatible_current') and e.get('alignment_valid'):
            if {a,b}&assigned:
                raise ValueError('Confirmed edges collapse neighboring identities from one source')
            assigned.update((a,b))
            groups.append(dict(id=uid('part_link_group',*sorted((a,b))),members=[dict(id=a),dict(id=b)]))
    return dict(schema=1,run_id=run,sample='fixed_capture_part_links_'+mode,global_entities=groups,entity_links=edges)


def augment_baseline(baseline,part):
    """Two-rover trial only: preserve effective current baseline links; never re-activate stale edges."""
    groups={m['id']:g['id'] for g in baseline['global_entities'] for m in g['members']}
    best={}; frozen=set()
    for e in baseline['entity_links']:
        if not e.get('alignment_valid') or not e.get('compatible_current'):continue
        key=tuple(sorted(e['members']))
        used=bool(e.get('active') and e['members'][0] in groups and groups.get(e['members'][1])==groups[e['members'][0]])
        best[key]=dict(e,active=used,state='accepted' if used else 'proposed')
        if used:frozen.update(key)
    for e in part['entity_links']:
        if not e.get('alignment_valid') or not e.get('compatible_current'):continue
        key=tuple(sorted(e['members']))
        if best.get(key,{}).get('active'):continue
        if e.get('active') and frozen.intersection(key):
            best[key]=dict(e,active=False,state='proposed',reason='confirmed_endpoint_occupied')
        else:
            best[key]=dict(e)
            if e.get('active'):frozen.update(key)
    return list(best.values())


def compare_arms(backend,frames,ids,run_id,modes=('baseline','symmetric','anchor','additive')):
    """No ground truth or saved shared graph. All arms share the same effective local IDs."""
    original=assignment_index(frames,{}); effective=assignment_index(frames,ids)
    arms={}
    for mode in modes:
        b=fresh_backend(backend)
        b.keyframes={f['id']:f for f in frames}
        start=time.perf_counter()
        if mode=='baseline':
            match_step(b,frames,ids)
            snapshot=graph(b,run_id,mode)
        elif mode=='additive':
            if not {'baseline','anchor'}<=set(arms):
                raise ValueError('additive requires baseline and anchor first')
            edges=augment_baseline(arms['baseline']['snapshot'],arms['anchor']['snapshot'])
            snapshot=snapshot_for_parts(run_id,mode,edges,frames,ids)
            start-=arms['baseline']['elapsed_s']+arms['anchor']['elapsed_s']
        else:
            from collab_part_links import match_parts
            edges=match_parts(b,frames,ids,mode=mode)
            snapshot=snapshot_for_parts(run_id,mode,edges,frames,ids)
        arms[mode]=dict(snapshot=snapshot,elapsed_s=time.perf_counter()-start)
        if original!=assignment_index(frames,{}) or effective!=assignment_index(frames,ids):
            raise RuntimeError('Matcher unexpectedly changed local segment ownership')
    return arms


def exact_capture_support(link):
    """Ordered pair of (frame, raw surface IDs) from the actual comparison.

    Baseline matches pooled parts within each capture: don't invent one-to-one
    part matches by multiplying two sets. The experimental arm records each
    compared pair separately.
    """
    for w in link.get('witness_parts',()):
        f,g=w['frames']; i,j=w['local_ids']
        yield ((f,(str(i),)),(g,(str(j),)))
    if 'witness_parts' not in link:
        for w in link.get('capture_examples',()):
            f,g=w['frames']; a,b=link['members']
            sources=link.get('witness_surfaces',{})
            if f in sources.get(a,{}) and g in sources.get(b,{}):
                yield ((f,tuple(map(str,sources[a][f]))),(g,tuple(map(str,sources[b][g]))))


def audit_points(sim_dir,frames,arms,*,physical_surfaces=False):
    """Label individual witness points using the ordered frozen Gazebo capture poses only after prediction."""
    from object_truth import ObjectTruth
    needed=defaultdict(set)
    for res in arms.values():
        for e in res['snapshot']['entity_links']:
            for pair in exact_capture_support(e):
                for f,sids in pair: needed[f].update(sids)
    scene=ObjectTruth.from_sdf(Path(sim_dir)/'world'/'crossmaps_lab.sdf',physical_surfaces=physical_surfaces)
    truth=json.loads((Path(sim_dir)/'probe-keyframe-truth.json').read_bytes())['frames']
    out={}
    for f in frames:
        fid=f['id']
        if fid not in needed:continue
        stride=POLICY['stride']
        labels=scene.label(f['depth'],f['K'],np.asarray(truth[fid]['T_world_camera']),stride=stride)
        for s in f['surfaces']:
            sid=str(s['local_id'])
            if sid not in needed[fid]:continue
            pts=s['points_camera']
            votes=surface_votes(pts,f['depth'],f['K'],labels,scene.instances,stride)
            out[fid,sid]=(votes,len(pts))
    return out


def result_of(left,right):
    if left is None or right is None: return 'unscored'
    if left!=right:return 'different'
    return 'structure_only' if left==BACKGROUND else 'same_object'


def witness_purity(link,observed):
    unique=[set(),set()]; pair_classes=Counter()
    def support(keys):
        votes=Counter(); total=0
        for key in keys:
            point_votes, points=observed[key]
            votes.update(point_votes); total+=points
        return votes,total
    for pair in sorted(set(exact_capture_support(link))):
        truth=[]
        for index,(fid,sids) in enumerate(pair):
            keys={(fid,s) for s in sids}
            unique[index].update(keys)
            v,n=support(keys)
            truth.append(classify(v,n)[0])
        pair_classes[result_of(*truth)]+=1
    ends=[]
    for keys in unique:
        votes,n=support(keys)
        objects=[(k,v) for k,v in votes.most_common() if k!=BACKGROUND]
        # Report all counts so the 20% descriptive flag is not an opaque gate.
        mixed=bool(len(objects)>=2 and objects[1][1]>=.2*sum(votes.values()))
        ends.append(dict(surface_observations=len(keys),points=n,labeled_points=sum(votes.values()),
                         known_votes=dict(votes.most_common()),neighbor_spill=mixed))
    return dict(endpoints=ends,pair_views=dict(sorted(pair_classes.items())))


def score_arm(cohort,ids,result,point_votes=None):
    snapshot=result['snapshot']
    c=score_cohort(cohort,entity_ids=ids,identity_snapshot=snapshot)['collaborative']
    votes=defaultdict(Counter)
    for r in cohort['rows']:
        raw=ids.get((r['frame'],r['raw_sid']),r['raw_eid'])
        if raw is not None and r['truth'] is not None:
            votes[uid('entity',r['robot'],r['session'],str(raw))][r['truth']]+=1
    def top(key):
        v=votes[key]
        return v.most_common(1)[0][0] if v and v.most_common(1)[0][1]>=POLICY['min_majority']*sum(v.values()) else None
    active={r['link'] for r in c['link_results']}
    details=[]
    for e in snapshot['entity_links']:
        is_active=e['id'] in active
        if not (is_active or e.get('compatible_current')): continue
        labels=[top(m) for m in e['members']]
        row=dict(id=e['id'],members=e['members'],state=e['state'],effective=is_active,truth=labels,
                 parent_class=result_of(*labels))
        if point_votes is not None:row['witness']=witness_purity(e,point_votes)
        if e.get('reason'):row['reason']=e['reason']
        row['witnesses_reported']=sum(1 for _ in exact_capture_support(e))
        row['witnesses_passing']=e.get('witness_count',e.get('capture_pairs'))
        details.append(row)
    return dict(accepted={k:c[k] for k in ('correct_links','wrong_links','unscored_links','structure_only_links',
                     'recovered_shared_visible_objects','shared_visible_objects','both_rovers_entity_support','recovered_names')},
                pending=c['current_proposals'],compute_s=round(result['elapsed_s'],4),links=details)


def experiment(sim_dir,modes):
    sim_dir=Path(sim_dir)
    b,frames,ids=load_inputs(sim_dir)
    arms=compare_arms(b,frames,ids,sim_dir.name,modes)
    # Only now allow the score path to read simulated world / true poses.
    cohort=load_cohort(sim_dir)
    points=audit_points(sim_dir,frames,arms)
    scored={k:score_arm(cohort,ids,r,points) for k,r in arms.items()}
    if 'baseline' in scored:
        base=set(scored['baseline']['accepted']['recovered_names'])
        for s in scored.values():
            names=set(s['accepted']['recovered_names'])
            s.update(objects_gained=sorted(names-base),objects_lost=sorted(base-names))
    fingerprint=lambda data:hashlib.sha256(data).hexdigest()
    source_hashes={p.name:fingerprint(p.read_bytes()) for p in
                   [Path(__file__),APP/'collab_backend.py',APP/'collab_membership.py',APP/'collab_part_links.py',APP/'collab_anchor_parts.py']
                   if p.is_file()}
    hashed_ids=sorted((list(key),val) for key,val in assignment_index(frames,ids).items())
    return dict(schema=1,run=sim_dir.name,captures=len(frames),scored_links_only_at_fixed_estimated_poses=True,
                surfaces=len(hashed_ids),surfaces_with_parent=sum(e is not None for _,e in hashed_ids),
                local_owners_sha256=fingerprint(json.dumps(hashed_ids).encode()),local_membership_changes=0,
                scorer_sha256=fingerprint((Path(__file__).parent/'score_entities.py').read_bytes()+b'\0'+(Path(__file__).parents[1]/'object_truth.py').read_bytes()),
                source_hashes=source_hashes,arms=scored)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sim_dir',type=Path)
    p.add_argument('--arms',nargs='+',default=['baseline','symmetric','anchor','additive'])
    p.add_argument('--output',type=Path,help='Create new JSON file; existing files are never overwritten')
    args=p.parse_args()
    data=json.dumps(experiment(args.sim_dir,args.arms),indent=2,allow_nan=False)+'\n'
    if args.output:
        with args.output.open('x',encoding='utf-8') as stream:stream.write(data)
    else: print(data,end='')

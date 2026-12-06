"""Registration off/on with identical saved RGB-D captures and original graph factors.

The estimator sees all stored local IDs and no Gazebo poses, room names, or
known object memberships. Start each arm with an empty identity registry.
This is a paired terminal recomputation, not a second drive or a PGO on/off
test. Ground truth is used only by the independent judge after both decisions.
"""
from collections import Counter,defaultdict
from pathlib import Path
import argparse
import copy
import hashlib
import json
import math
from itertools import product
import time

import numpy as np
from replay_part_groups import graph
from replay_part_links import load_inputs
from score_entities import BACKGROUND,load_cohort,score_cohort,uid
from score_recorded_shared_ids import summarize

CRATE='tile_atrium/potting_crate'
CAN='tile_atrium/watering_can'


def targets_and_duplicates(c,snap,summary,pots,cohort,ids):
    """Count *different effective canonical IDs*, not proposal edges or views."""
    groups={m['id']:g['id'] for g in snap['global_entities'] for m in g['members']}
    links={e['id']:e for e in snap['entity_links']}
    correct=defaultdict(set); members=defaultdict(dict)
    mixed={x['link'] for x in summary['mixed']}
    by_name=defaultdict(lambda:defaultdict(set))
    for row in c['link_results']:
        lid=row['link'];left,right=links[lid]['members']
        if groups[left]!=groups[right]:raise ValueError('Unjoined canonical ID in effective link result')
        gid=groups[left]; outcome=row['outcome']
        for name in set(row['truth'])-{None,BACKGROUND}:
            by_name[name][outcome].add(gid)
            if lid in mixed:by_name[name]['mixed'].add(gid)
            if outcome=='correct':
                correct[name].add(gid);members[name][gid]=lid
    duplicates={n:sorted(gids) for n,gids in correct.items() if len(gids)>1}
    statuses={name:dict(jointly_visible=name in c['shared_visible_names'],all_confirmed_group_votes={},**{
        outcome:sorted(by_name[name][outcome]) for outcome in ('correct','wrong','unscored','mixed')})
        for name in sorted({CRATE,CAN,*pots})}
    # Audit even an unscored/mixed canonical group whose minority support
    # touched a pot. Majority labels alone would hide that contamination.
    votes=defaultdict(Counter)
    for row in cohort['rows']:
        key=row['frame'],row['raw_sid'];e=ids.get(key,row['raw_eid'])
        if e is not None:votes[uid('entity',row['robot'],row['session'],str(e))].update(cohort['point_votes'][key][0])
    for group in snap['global_entities']:
        if len(group['members'])<2:continue
        for name,info in statuses.items():
            if any(votes[m['id']][name] for m in group['members']):
                info['all_confirmed_group_votes'][group['id']]=[
                    dict(robot=m['robot_id'],local_id=m['local_id'],target_votes=votes[m['id']][name],
                         known_votes=dict(votes[m['id']].most_common())) for m in group['members']]
    return dict(targets=statuses,duplicate_confirmed_ids=duplicates,
                excess_confirmed_ids=sum(len(v)-1 for v in duplicates.values())),members


def relative_error(estimate,truth):
    delta=np.linalg.inv(truth)@estimate
    return float(np.linalg.norm(delta[:3,3])),math.degrees(math.acos(float(np.clip((np.trace(delta[:3,:3])-1)/2,-1,1))))


def metrics(rows):
    if not rows:return dict(pairs=0,translation_rmse_m=None,rotation_rmse_deg=None)
    rmse=np.sqrt(np.mean(np.square(rows),axis=0))
    return dict(pairs=len(rows),translation_rmse_m=float(rmse[0]),rotation_rmse_deg=float(rmse[1]))


def pose_comparison(pairs,poses,corrected,truth):
    """Use actual optical camera poses AFTER each arm's graph solve; no matching or GT fitting."""
    history={k:[] for k in ('off','on')}
    translated_better=rotated_better=0
    for a,b in pairs:
        expected=np.linalg.inv(truth[b])@truth[a]
        baseline=np.linalg.inv(poses[b])@poses[a]
        old=relative_error(baseline,expected)
        new=relative_error(np.linalg.inv(corrected[b])@corrected[a],expected)
        history['off'].append(old);history['on'].append(new)
        translated_better+=int(new[0]<old[0]-1e-8);rotated_better+=int(new[1]<old[1]-1e-6)
    return {**{k:metrics(v) for k,v in history.items()},'improved_translation_pairs':translated_better,
            'improved_rotation_pairs':rotated_better}


def first_anchored_pose(poses,truth,reference,robots):
    """One gauge anchor for the *whole* map, never separate fits to each rover."""
    anchor=truth[reference]@np.linalg.inv(poses[reference])
    err={fid:relative_error(anchor@p,truth[fid]) for fid,p in poses.items() if fid in robots}
    rows={'whole_route':list(err.values()),**{r:[e for fid,e in err.items() if robots[fid]==r] for r in set(robots.values())}}
    result={}
    for k,values in rows.items():
        data=metrics(values); data['poses']=data.pop('pairs');result[k]=data
    return result


def camera_table(arm):
    from collab_shared_ids import shared_camera_ids
    sessions={r:arm.sessions[s]['session_id'] for r,s in arm.robots.items()}
    robots=[]
    for r,s in arm.robots.items():
        sids=arm.sessions[s]['submap_ids'];aligned=bool(sids and arm.submaps[sids[-1]]['aligned'])
        robots.append(dict(robot_id=r,session_id=sessions[r],aligned=aligned,
                           alignment_state='confirmed' if aligned else 'unaligned'))
    # Same current-session and effective-edge checks as the actual dashboard.
    snap=dict(robots=robots,global_entities=arm._entity_cache,entity_links=list(arm.entity_links.values()))
    return {r:shared_camera_ids(snap,r,s,sessions) for r,s in sessions.items()}


def render_confirmed(name,gid,lid,off,on,directory,run):
    """Same actual RGB captures in both arms. Project only retained measured pixels."""
    import cv2
    from collab_shared_projection import projection_from_keyframe,render_shared_projection_with_ids
    link=on.entity_links[lid]; tables=[camera_table(b) for b in (off,on)]
    for sample in link.get('capture_examples',()):
        fs=sorted([on.keyframes[k] for k in sample['frames']],key=lambda f:f['robot_id'])
        if len(fs)!=2 or fs[0]['robot_id']==fs[1]['robot_id']:continue
        captured=[projection_from_keyframe(f,0.) for f in fs]
        if any(x is None for x in captured):continue
        rows=[];ok=True
        for mode,table in zip(('Off','On'),tables):
            panels=[]
            for f,p in zip(fs,captured):
                robot=f['robot_id'];jpeg,visible,_=render_shared_projection_with_ids(p,table[robot])
                if mode=='On' and gid not in visible:ok=False
                image=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
                h,w=image.shape[:2];title=np.full((42,w,3),22,np.uint8)
                cv2.putText(title,f'{mode}  {robot}  {f["id"]}',(10,26),cv2.FONT_HERSHEY_SIMPLEX,.58,(240,240,240),1,cv2.LINE_AA)
                panels.append(np.vstack((title,image)))
            rows.append(np.hstack(panels))
        if not ok:continue
        path=directory/f'{run}-{name.split("/")[-1]}-{gid}.jpg'
        encoded=cv2.imencode('.jpg',np.vstack(rows),[int(cv2.IMWRITE_JPEG_QUALITY),89])[1]
        with path.open('xb') as out:out.write(encoded.tobytes())
        return dict(file=path.name,canonical_id=gid,frame_ids=[f['id'] for f in fs])
    return None


def terminal_backend(backend,frames,config):
    from collab_backend import Backend
    arm=Backend(config=config)  # brand-new caches/decisions; no writable store
    arm.robots=copy.deepcopy(backend.robots);arm.reference_session=backend.reference_session
    frameids={f['id'] for f in frames};arm.revision=backend.revision
    for fg in frames:
        f=dict(fg);arm.keyframes[f['id']]=f
        # Pixels/observations shared read-only; transforms are independent.
        for name in ('T_local_camera','T_submap_camera'):f[name]=f[name].copy()
    def prefix(keys):
        selected=[k for k in keys if k in frameids]
        if selected!=keys[:len(selected)]:raise ValueError('Scored frames are not a chronological checkpoint prefix')
        return selected
    for key,s in backend.submaps.items():
        keep=prefix(s['keyframe_ids'])
        if not keep:continue
        arm.submaps[key]={k:copy.deepcopy(v) for k,v in s.items() if k not in ('points','colors','keyframe_ids')}
        sm=arm.submaps[key];sm['keyframe_ids']=keep;sm['aligned']=False;sm['T_world_submap']=sm['T_local_submap'].copy()
        for fid in keep:
            f=arm.keyframes[fid];f['T_submap_camera']=np.linalg.inv(sm['T_local_submap'])@f['T_local_camera']
        arm._rebuild_submap(sm)  # do not reuse the parked tail of a partial packet
    for key,s in backend.sessions.items():
        selected=prefix(s['keyframe_ids'])
        if not selected:raise ValueError('Source has no scored frames')
        arm.sessions[key]=copy.deepcopy(s)
        arm.sessions[key].update(keyframe_ids=selected,submap_ids=[sm for sm in s['submap_ids'] if sm in arm.submaps])
    for k,e in backend.constraints.items():
        # A saved decision is not a time series: dropping later loops cannot
        # undo their influence on earlier confirmations or withdrawals. Only
        # trim parked captures that did not contribute cross-rover evidence.
        if e['kind']=='loop' and not {e['source_frame'],e['target_frame']}<=frameids:
            raise ValueError('Post-terminal loop evidence: need a frozen graph checkpoint')
        if e['source'] not in arm.submaps or e['target'] not in arm.submaps:continue
        arm.constraints[k]=copy.deepcopy(e)
    arm._revision_pairs=copy.deepcopy(backend._revision_pairs)
    arm.candidates={k:copy.deepcopy(c) for k,c in backend.candidates.items()
                    if c.get('source') in frameids and c.get('target') in frameids}
    return arm


def run_match(backend,frames,flag):
    config=dict(backend.config,object_rgbd_certificates=True,rendezvous_registration=flag)
    arm=terminal_backend(backend,frames,config)
    start=time.perf_counter();arm._optimize();arm._update_entities()
    return arm,round(time.perf_counter()-start,3)


def experiment(directory,render_dir=None):
    from object_truth import ObjectTruth
    d=Path(directory).resolve()
    if render_dir is not None:
        render_dir=Path(render_dir).resolve(strict=True)
        if '.runtime' in render_dir.parts or not render_dir.is_dir():raise ValueError('Use existing derived-artifact directory outside recordings')
    b,frames,_=load_inputs(d)
    arms={mode:run_match(b,frames,flag) for mode,flag in (('off',False),('on',True))}
    # Never choose the experiment arms, schedule, or registration pairs using
    # the oracle. Only the following report and illustrative rendering see it.
    cohort=load_cohort(d,physical_surfaces=True,include_point_votes=True)
    truth={k:np.asarray(v['T_world_camera']) for k,v in json.loads((d/'probe-keyframe-truth.json').read_bytes())['frames'].items()}
    scene=ObjectTruth.from_sdf(d/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    pots={n for n in scene.instances.values() if n.startswith(('tile_atrium/terracotta_','atrium_rubber_plant/'))}
    results={};members={}
    for mode,(arm,elapsed) in arms.items():
        ids=arm.inferred_memberships;snap=graph(arm,d.name,mode)
        summary=summarize(cohort,snap,ids,keep_masks=True)
        c=score_cohort(cohort,entity_ids=ids,identity_snapshot=snap)['collaborative']
        details,members[mode]=targets_and_duplicates(c,snap,summary,pots,cohort,ids)
        results[mode]={**summary,**details,'compute_s':elapsed,'graph_status':arm.graph_status}
    baseline,enabled=(arms[k][0] for k in ('off','on'))
    def poses(arm):
        return {k:arm.submaps[f['submap_id']]['T_world_submap']@f['T_submap_camera'] for k,f in arm.keyframes.items()}
    # Only count relative poses between confirmed shared references.
    aligned={f['id'] for f in frames if all(arm.submaps[f['submap_id']]['aligned'] for arm in (baseline,enabled))}
    see=lambda robot:[k for k,visible in cohort['visibility'][robot].items() if k in aligned and visible&{CAN,CRATE}]
    pairs=[(a,g) for a in see('rover_a') for g in see('rover_b')]
    before,after=poses(baseline),poses(enabled)
    rooms={}
    for room in ('reading_nook/','pump_gallery/'):
        vis={r:{fid:{n for n in ns if n.startswith(room)} for fid,ns in per.items() if fid in aligned}
             for r,per in cohort['visibility'].items()}
        co=[(a,g) for a,g in product(vis['rover_a'],vis['rover_b'])
            if vis['rover_a'][a]&vis['rover_b'][g]]
        rooms[room.rstrip('/')]=pose_comparison(co,before,after,truth)
    ref=baseline.sessions[baseline.reference_session]['keyframe_ids'][0]
    robots={f['id']:f['robot_id'] for f in frames if f['id'] in aligned}
    common_ids='\n'.join(sorted(f['id'] for f in frames))
    report=dict(schema=1,run=d.name,same_capture_count=len(frames),
        frame_ids_sha256=hashlib.sha256(common_ids.encode()).hexdigest(),method=__doc__.strip(),
        mixed_definition='Either full local endpoint of an effective edge has a second named instance with >=20% of known point votes; overlaps correctness.',
        duplicate_definition='Multiple effective canonical IDs have both endpoints classified as the same named truth instance.',
        results=results,atrium_pose_cohort='All retained, aligned A×B captures individually showing the can or crate above the standard visibility threshold, regardless of accepted links.',
        other_rooms_pose_cohort='For each non-atrium meeting, both cameras see at least one identical named furnishing from that room above the visibility threshold.',
        other_rooms_pose=rooms,anchor_id=ref,
        first_anchored_pose={k:first_anchored_pose(p,truth,ref,robots) for k,p in (('off',before),('on',after))},
        common_aligned_captures=len(aligned),atrium_pose=pose_comparison(pairs,before,after,truth))
    if render_dir is not None:
        report['rendered']={};report['render_note']='Sparse, original depth-tested samples on unchanged RGB, not regenerated dense masks.'
        for name in (CAN,CRATE,*sorted(pots)):
            for gid,lid in sorted(members['on'].get(name,{}).items()):
                obs=render_confirmed(name,gid,lid,baseline,enabled,render_dir,d.name)
                if obs:report['rendered'].setdefault(name,[]).append(obs)
    return report


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--render-dir',type=Path,help='Existing output folder outside recordings; only creates NEW witness JPEGs.')
    p.add_argument('--output',type=Path,help='New JSON outside recordings; existing files are never overwritten.')
    a=p.parse_args()
    if a.output and ('.runtime' in a.output.resolve().parts or a.output.exists()):p.error('Use a new output file outside recordings.')
    report=json.dumps(experiment(a.run,a.render_dir),allow_nan=False,indent=2)+'\n'
    if a.output:
        with a.output.open('x',encoding='utf-8') as out:out.write(report)
    else:print(report,end='')


"""Replay a frozen backend; diagnose geometry changes using simulator truth only afterwards."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import numpy as np

from preassign_shared import predict
from collab_config import load_config
from collab_evaluation import error


def trace(clip, inputs, config):
    m=json.loads((clip/'manifest.json').read_bytes())
    snapshots=[]; active=(); nrevisions=0
    def observe(b,h):
        nonlocal active,nrevisions
        current=tuple(sorted(k for k,e in b.constraints.items() if e['kind']=='loop' and e['active']))
        revisions=list(b._revision_history)
        if current!=active or len(revisions)!=nrevisions:
            decisions=list(b._revision_pairs.values())
            snapshots.append(dict(stamp=h['stamp'],robot=h['robot'],active=list(current),previous=list(active),
                revision_events=copy.deepcopy(revisions[nrevisions:]),
                families=copy.deepcopy(decisions[0].get('families',[])) if decisions else []))
        active=current;nrevisions=len(revisions)
    b,_,heads,_,_=predict(clip,{'robots':m['robots']},inputs,load_config(config)['backend'],observe_ingest=observe)
    # From here on inference is complete. Compare optical->optical transforms
    # at their *own* two capture times; never compare simultaneous robot poses.
    gt={}
    for h in heads:
        with np.load(clip/'evaluation'/h['rel'],allow_pickle=False) as d:
            gt[h['id']]=d['T_world_camera']
    def phase(t):
        for w in m.get('route_windows',[]):
            if t<w['start_ns']:return 'drive_to/'+w['id']
            if t<=w['end_ns']:return 'dwell/'+w['id']
        return 'after_route'
    edges={}; relations={}
    for key,e in b.constraints.items():
        if e['kind']!='loop':continue
        src,dst=e['source_frame'],e['target_frame']
        a,z=b.keyframes[src],b.keyframes[dst]
        true=np.linalg.inv(gt[dst])@gt[src]
        t,r=error(e['T_targetcamera_sourcecamera'],true)
        observed=e['T_targetlocal_sourcelocal']
        ideal=z['T_local_camera']@true@np.linalg.inv(a['T_local_camera'])
        if a['robot_id']!='rover_a':
            observed,ideal=np.linalg.inv(observed),np.linalg.inv(ideal)
        relations[key]=(observed,ideal)
        edges[key]=dict(state=e['state'],keyframes=[src,dst],source_phase=phase(a['stamp_ns']),
            target_phase=phase(z['stamp_ns']),camera_translation_error_m=t,camera_rotation_error_deg=r)
    for s in snapshots:
        s['phase']=phase(s['stamp']); s['sim_elapsed_s']=(s['stamp']-m['origin_ns'])*1e-9
        for event in s['revision_events']:
            event.pop('time',None)
            trigger=event['trigger_edge']
            if trigger not in relations:continue
            differences={}
            for old in s['previous']:
                obs=error(relations[old][0],relations[trigger][0])
                true=error(relations[old][1],relations[trigger][1])
                differences[old]=dict(measured_translation_m=obs[0],measured_rotation_deg=obs[1],
                                       gt_implied_translation_m=true[0],gt_implied_rotation_deg=true[1])
            event['previous_vs_trigger_session_transforms']=differences
    return dict(schema=1,clip=clip.name,captures=len(heads),native_retained=len(b.keyframes),
                loop_end_states=dict(Counter(e['state'] for e in edges.values())),
                switch_events=snapshots,edges=edges)


def camera_separation(old, new):
    """Compare B<-A and the inverse at the measured cameras, not just at the origin."""
    i,j = old[0],new[0]
    return max(np.linalg.norm((x@p)[:3,3]-(y@p)[:3,3]) for k in (old,new)
               for x,y,p in [(i,j,k[1]),(np.linalg.inv(i),np.linalg.inv(j),k[2])])


def compact(clip, inputs, config, raw, shared):
    from collab_backend import identifier
    r=json.loads(raw.read_bytes()); s=json.loads(shared.read_bytes())
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if (r['captures']!=s['captures'] or r['native_retained']!=s['retained'] or
        r['loop_end_states']!=s['cross_constraint_states'] or sha(clip/'manifest.json')!=s['clip_manifest_sha256']
        or sha(config)!=s['config_sha256']):
        raise ValueError('Not the same completed stock prediction')
    m=json.loads((clip/'manifest.json').read_bytes()); camera={}
    for robot,rows in m['robots'].items():
        for row in rows:
            p=row['path']
            with np.load(inputs/p,allow_pickle=False) as d, np.load(clip/'evaluation'/p,allow_pickle=False) as truth:
                v=json.loads(d['metadata'].item())
                camera[identifier('keyframe',robot,v['session_id'],v['seq'])]=(robot,d['T_local_camera'],truth['T_world_camera'])
    def geometry(edge):
        a,b=[camera[k] for k in edge['keyframes']]
        if a[0]!='rover_a':a,b=b,a
        if (a[0],b[0])!=('rover_a','rover_b'):raise ValueError('Not a cross-rover edge')
        # Local B <- B camera <- world <- A camera <- local A.
        return (b[1]@np.linalg.inv(b[2])@a[2]@np.linalg.inv(a[1]),a[1],b[1])
    def span(xs):
        return dict(min=float(min(xs)),max=float(max(xs))) if xs else None
    edges=r['edges']; events=[]
    for snap in r['switch_events']:
        rec=dict(robot=snap['robot'],stamp_ns=snap['stamp'],sim_elapsed_s=snap['sim_elapsed_s'],
                 period=snap['phase'],previous_count=len(snap['previous']),active_count=len(snap['active']))
        for e in snap['revision_events']:
            diffs=e['previous_vs_trigger_session_transforms']
            trigger=edges[e['trigger_edge']]; older=[edges[k] for k in diffs]
            rec['revision']=dict(
                action=e['action'],reason=e['reason'],incumbent_support=e['incumbent_support'],
                challenger_support=e['challenger_support'],trigger_edge=e['trigger_edge'],trigger_measurement=trigger,
                incumbent_camera_error_range={k:span([x[k] for x in older]) for k in
                    ('camera_translation_error_m','camera_rotation_error_deg')},
                session_origin_difference_range={k:span([x[k] for x in diffs.values()]) for k in
                    ('measured_translation_m','gt_implied_translation_m','measured_rotation_deg','gt_implied_rotation_deg')},
                gt_implied_difference_at_measured_cameras_m=span([camera_separation(geometry(x),geometry(trigger)) for x in older]),
                previous_edges=sorted(diffs),candidate_families=snap['families'])
        events.append(rec)
    return dict(schema=1,backend_arm='stock',scope='Same full-route systematic RGB-D schedule. Trace observes decisions after each native ingest. Gazebo optical pose at each frame\'s own timestamp judges completed predictions only.',
        trace_sha256=sha(raw),clip_manifest_sha256=s['clip_manifest_sha256'],config_sha256=s['config_sha256'],
        stock_shared_report_sha256=sha(shared),captures=r['captures'],native_retained=r['native_retained'],
        loop_end_states=r['loop_end_states'],geometry_check=dict(
            tolerances=dict(translation_m=.1,rotation_deg=5.),total=len(edges),
            within_tolerance=sum(v['camera_translation_error_m']<=.1 and v['camera_rotation_error_deg']<=5 for v in edges.values())),
        transitions=events)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('clip','inputs','config','out'):p.add_argument(k,type=Path)
    p.add_argument('--summarize',type=Path,help='grade and compact a finished trace, without another prediction')
    p.add_argument('--stock-shared',type=Path,help='exact original stock shared report for receipt validation')
    a=p.parse_args()
    if a.out.exists():p.error('supply a new output file')
    if bool(a.summarize) != bool(a.stock_shared):p.error('supply both --summarize and --stock-shared')
    d=compact(a.clip,a.inputs,a.config,a.summarize,a.stock_shared) if a.summarize else trace(a.clip,a.inputs,a.config)
    with a.out.open('x') as out:json.dump(d,out,indent=2,allow_nan=False)

"""Paired retrospective boundary experiment. The query capture is never a donor.

Use the digest-bound *estimated* terminal graph for all arms, not ground-truth
camera poses. Native pixels/canonical IDs are fixed before independently judging
the result. This tests updating a boundary, NOT a new online identity decision.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np
from score_recorded_shared_ids import original_camera, raster_table, terminal_snapshot, meeting_pair
from score_entities import uid
from collab_camera_archive import decode
from collab_projective_evidence import View,refine
from collab_replay_cutoff import NAME,LIMIT
from collab_shared_projection import _label_styles,projection_step


def observe(d,frozen,stride):
    checkpoint=d/NAME
    if checkpoint.is_symlink() or checkpoint.stat().st_size>LIMIT:raise ValueError("Invalid estimator checkpoint")
    raw=checkpoint.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=frozen['estimator_cutoff_sha256']:raise ValueError("Checkpoint digest mismatch")
    cut=json.loads(raw);graph=terminal_snapshot(d,frozen)
    if (cut['run_id']!=d.name or cut['manually_edited'] or cut['kind']!='terminal_estimator_geometry'
            or cut['config']['shadow_mode'] or set(cut['frames'])!=set(frozen['frames'])):raise ValueError("Wrong estimator cohort")
    if not 2<=len(cut['frames'])<=256:raise ValueError("Boundary evaluation needs 2–256 retained captures")
    membership={m['id']:g['id'] for g in graph['global_entities'] for m in g['members']}
    effective={}
    for edge in graph['entity_links']:
        a,b=edge['members']
        if (edge['state']=='accepted' and all(edge.get(k) is True for k in ('active','alignment_valid','compatible_current'))
                and membership.get(a) and membership[a]==membership.get(b)):effective.update({a:membership[a],b:membership[b]})
    gids={g:i for i,g in enumerate(sorted(set(effective.values())),1)}
    views=[];stamps={}
    camera_index={fid:{k:row[k] for k in ('stamp_ns','robot')} for fid,row in frozen['frames'].items()}
    sample_count=0
    for fid in sorted(cut['frames']):
        src,sm,stamp,rel=cut['frames'][fid];s=cut['packets'][sm]
        if not s['aligned']:raise ValueError("Cannot combine unaligned source geometry")
        f=original_camera(d,camera_index,fid);r=decode(f,0.)
        if r is None:raise ValueError("Requires exact capture ownership for every scored frame")
        if (src,sm,stamp)!=(f['source_id'],f['submap_id'],f['stamp_ns']):raise ValueError("Capture/pose mismatch")
        step=projection_step(f['depth'].shape)
        if stride%step:raise ValueError("Raster/sample grids do not align")
        sample_count+=f['depth'][::stride,::stride].size
        if sample_count>10_000_000:raise ValueError("Boundary replay exceeds sampled-pixel budget; use --stride 8")
        table=raster_table(f,r,effective)
        _,idx,_,styles=_label_styles(r,table)
        idx=idx[::stride//step,::stride//step]
        slots=np.array([gids[style[2]] if style and style[2] else 0 for style in styles],np.int16)[idx]
        local=np.array([bool(style and style[0].startswith('Local ') and not style[0].endswith('?')) for style in styles])[idx]
        contested=np.zeros(slots.shape,bool)
        if r.mask_owners is not None:
            bits=r.mask_owners[::stride//step,::stride//step]
            linked=bits.dtype.type(sum(1<<i for i,k in enumerate(r.mask_ids) if k in table))
            # Withheld because two measured owners disagree != unowned.
            contested=((bits&linked)!=0)|((bits&(bits-np.ones((),bits.dtype)))!=0)
        K=np.asarray(f['K'],float).copy(); K[:2,:]/=stride
        seeds=defaultdict(list)
        for surf in f['surfaces']:
            eid=surf.get('entity_id')
            g=effective.get(uid('entity',f['robot_id'],f['session_id'],str(eid))) if eid is not None else None
            if g:seeds[gids[g]].append(surf['points_camera'])
        views.append(View.measured(fid,f['robot_id'],np.asarray(s['T_world_submap'])@rel,K,
                f['depth'][::stride,::stride],f['rgb'][::stride,::stride],slots,local,
                {i:np.vstack(v) for i,v in seeds.items()},contested))
        stamps[fid]=stamp
    return views,stamps,gids


def split(views,stamps,meet):
    # Deterministic strata per rover, plus the preselected atrium pair even if
    # not on the 1-in-3 grid. Held-out here means no test camera donates votes.
    held=set(meet);by=defaultdict(list)
    for v in views:by[v.rover].append(v)
    for seq in by.values():held.update(v.key for v in sorted(seq,key=lambda v:(stamps[v.key],v.key))[1::3])
    return [v for v in views if v.key not in held],[v for v in views if v.key in held]


def attribution(donors,labels):
    """Name native IDs for scoring from donor captures only, same on both rovers."""
    counts=defaultdict(lambda:defaultdict(Counter));total=Counter()
    for v in donors:
        g=labels[v.key]
        for i in np.unique(v.native[v.native>0]):
            owned=v.native==i;total[int(i),v.rover]+=int(owned.sum())
            k,n=np.unique(g[owned&(g>=0)],return_counts=True)
            counts[int(i)][v.rover].update({int(a):int(b) for a,b in zip(k,n)})
    out={}
    for i,src in counts.items():
        if len(src)!=2:continue
        top=[v.most_common(1)[0][0] if sum(v.values())>=max(24,.5*total[i,rover]) and max(v.values())>=.7*sum(v.values()) else None for rover,v in src.items()]
        if top[0]==top[1] and top[0] is not None:out[i]=top[0]
    return out


def totals(x):
    tp,fp,fn=x
    return dict(tp=int(tp),fp=int(fp),fn=int(fn),iou=round(tp/(tp+fp+fn),5) if tp+fp+fn else None,
                precision=round(tp/(tp+fp),5) if tp+fp else None,recall=round(tp/(tp+fn),5) if tp+fn else None)


def experiment(d,stride=4):
    frozen=json.loads((d/'probe-keyframe-truth.json').read_text())
    views,stamps,gids=observe(d,frozen,stride)
    pair=meeting_pair(json.loads((d/'route.json').read_text())['windows'],frozen['frames'],'tile_atrium')
    meet=pair[1:] if pair else ()
    donors,queries=split(views,stamps,meet)
    arms=('native','earlier_same','earlier_both','all_both','all_require_peer','unguarded','no_target_outline')
    pred={}
    for q in queries:
        prior=[v for v in donors if stamps[v.key]<stamps[q.key]]
        pred[q.key]=dict(native=q.native,earlier_same=refine(q,[v for v in prior if v.rover==q.rover]),
            earlier_both=refine(q,prior),all_both=refine(q,donors),all_require_peer=refine(q,donors,require_peer=True),
            unguarded=refine(q,donors,guarded=False,require_anchors=False),
            no_target_outline=refine(q,donors,preserve_outline=False))
    # Predictions are frozen. Only now expose ground-truth poses and instances to the judge.
    from object_truth import ObjectTruth
    scene=ObjectTruth.from_sdf(d/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    labels={v.key:scene.label(v.depth,v.K,np.asarray(frozen['frames'][v.key]['T_world_camera'])) for v in views}
    assignment=attribution(donors,labels)
    lut=np.full(max(gids.values(),default=0)+1,-2,np.int32)
    for owner,truth in assignment.items():lut[owner]=truth
    count=defaultdict(lambda:defaultdict(lambda:np.zeros(3,np.int64)));edits=defaultdict(Counter);mid={}
    for q in queries:
        truth=labels[q.key];known=truth>=0
        for arm,ids in pred[q.key].items():
            named=lut[ids];changed=(ids!=q.native)&known;prior=lut[q.native]
            edits[arm].update(dict(changed=int(changed.sum()),right_after=int((changed&(named==truth)).sum()),
                right_before=int((changed&(prior==truth)).sum()),unknown_name=int((changed&(named<0)).sum()),
                replaced_positive=int((changed&(q.native>0)).sum())))
            for k in set(np.unique(truth[known]))|set(np.unique(named[known])):
                if k<=0:continue
                t=(truth==k);p=(named==k)&known
                row=np.array([(t&p).sum(),(p&~t).sum(),(t&~p).sum()])
                count[arm][scene.instances[int(k)]]+=row
                if q.key in meet and ('pot' in scene.instances[int(k)] or 'watering' in scene.instances[int(k)]):
                    mid.setdefault(q.key,{}).setdefault(arm,{})[scene.instances[int(k)]]=totals(row)
    def role(n):return 'wall' if n.startswith('architecture/wall/') else 'floor' if n.startswith('architecture/floor/') else 'furnishing'
    group={a:{r:totals(sum((c for n,c in count[a].items() if role(n)==r),np.zeros(3,np.int64))) for r in ('wall','floor','furnishing')} for a in arms}
    return dict(schema=1,run=d.name,kind='offline_held_out_surface_ownership',stride=stride,
        policy='registered-independent-depth-anchors-and-target-outline-v1',
        estimates='terminal estimated poses and canonical graph in every arm, not a causal graph replay',
        named_using='bilateral 70% native majority on donors only, at least 24 known samples and 50% known on each rover; no query pixels used for naming',
        donors=len(donors),held_out_queries=len(queries),eligible_captures=len(views),named_id_count=len(assignment),
        digest=frozen['estimator_cutoff_sha256'],joint_midpoint_frames=list(meet),roles=group,edits=edits,
        by_name={a:{n:totals(c) for n,c in count[a].items()} for a in arms},midpoint=mid)


def publish_to_dashboard(run, result):
    """Only publish this specific derived artifact. Do not modify a recording,
    follow a symlink, or overwrite an older result from another experiment."""
    runtime=Path(__file__).resolve().parents[1]/'.runtime'
    if (run.is_symlink() or run.resolve().parent!=runtime or run.name!=result['run'] or
            not (run/'probe-estimator-cutoff.json').is_file()):raise ValueError('Not this local completed simulation')
    path=run/'projective-boundaries.json'
    blob=(json.dumps(result,allow_nan=False,separators=(',',':'))+'\n').encode()
    if len(blob)>2*1024**2:raise ValueError('Derived result exceeds limit')
    with tempfile.NamedTemporaryFile(dir=run) as f:
        f.write(blob);f.flush()
        try:os.link(f.name,path)
        except FileExistsError:
            if (path.is_symlink() or not path.is_file() or path.stat().st_size!=len(blob)
                    or path.read_bytes()!=blob):raise ValueError('A different dashboard result already exists') from None


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--publish-dashboard',action='store_true',help='Publish the bounded result under this completed simulation for the optional UI card')
    p.add_argument('--output',type=Path);p.add_argument('--stride',type=int,choices=[4,8],default=4)
    args=p.parse_args()
    if args.output and (args.output.exists() or '.runtime' in args.output.resolve().parts):p.error('Choose a new report outside recording storage')
    data=experiment(args.run,args.stride)
    if args.output:
        with args.output.open('x') as fp:json.dump(data,fp,indent=2,allow_nan=False)
    if args.publish_dashboard:publish_to_dashboard(args.run,data)
    print(json.dumps({k:data[k] for k in ('donors','held_out_queries','roles','edits')},indent=2))

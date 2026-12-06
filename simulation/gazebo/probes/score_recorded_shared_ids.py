"""Score one actual terminal shared-ID graph and three stored-surface counterfactuals.

Read-only; no ROS, segmentation, or descriptor inference. The recomputations
start with empty link registries on the same terminal frame IDs at the same
estimated checkpoint poses. They are not chronological replays, and removing
the recorded mask surfaces cannot undo their impact on the online frontend.
"""
import argparse
from collections import Counter,defaultdict
import hashlib
import json
from pathlib import Path

from replay_part_groups import APP, fresh_backend, graph
from replay_part_links import load_inputs
from score_entities import BACKGROUND, load_cohort, score_cohort, uid


def is_mask(sid,eid):
    # Match the production source namespaces, not GT labels or overlap scores.
    return str(eid).startswith('mask:') or str(sid).startswith('maskseg:')


def predict(backend,frames,run):
    predictions={}
    for mode,keep_masks,cert in (('native_legacy',False,False),('native_rgbd',False,True),
                                 ('recorded_all_rgbd',True,True)):
        arm=fresh_backend(backend)
        arm.config=dict(backend.config,object_rgbd_certificates=cert)
        arm.keyframes={f['id']:dict(f,surfaces=[s for s in f['surfaces']
            if keep_masks or not is_mask(s['local_id'],s['entity_id'])]) for f in frames}
        arm._update_entities()
        predictions[mode]=(graph(arm,run,mode),dict(arm.inferred_memberships),keep_masks)
    return predictions


def endpoint_votes(cohort,rows,ids):
    votes=defaultdict(Counter)
    for r in rows:
        key=(r['frame'],r['raw_sid']); owner=ids.get(key,r['raw_eid'])
        if owner is None:continue
        votes[uid('entity',r['robot'],r['session'],str(owner))].update(cohort['point_votes'][key][0])
    return votes


def summarize(cohort,snap,ids,keep_masks,*,scored=None,known_votes=None):
    rows=[r for r in cohort['rows'] if keep_masks or not is_mask(r['raw_sid'],r['raw_eid'])]
    c=scored if scored is not None else score_cohort(dict(cohort,rows=rows),entity_ids=ids,identity_snapshot=snap)['collaborative']
    votes=known_votes if known_votes is not None else endpoint_votes(cohort,rows,ids)
    links={e['id']:e for e in snap['entity_links']}
    mixed=[];wrong=[];unscored=[]
    for result in c['link_results']:
        lid=result['link']
        subjects=[]
        for member in links[lid]['members']:
            v=votes[member]
            labels=[(k,n) for k,n in v.most_common() if k!=BACKGROUND]
            if len(labels)>=2 and labels[1][1]>=.2*sum(v.values()):
                subjects.append(dict(member=member,known_points=sum(v.values()),top=labels[:3]))
        if subjects:mixed.append(dict(link=lid,endpoints=subjects))
        if result['outcome']=='wrong':wrong.append(result)
        if result['outcome']=='unscored':unscored.append(result)
    by_type={}
    for group in ('furnishings','architecture'):
        def group_names(names):
            return sorted(n for n in names if n.startswith('architecture/')==(group=='architecture'))
        names=group_names(c['recovered_names'])
        by_type[group]=dict(recovered=len(names),jointly_visible=len(group_names(c['shared_visible_names'])),
                            recovered_names=names)
    return dict(effective_links=c['effective_links'],correct_named_links=c['correct_links'],
                unnamed_structure_only_links=c['structure_only_links'],wrong_links=c['wrong_links'],
                unscored_links=c['unscored_links'],mixed_endpoint_links=len(mixed),
                both_rovers_entity_support=c['both_rovers_entity_support'],**by_type,
                wrong=wrong,unscored=unscored,mixed=mixed)


def terminal_snapshot(d,frozen):
    terminal=frozen.get('identity_snapshot') or {}
    if (frozen.get('schema')!=1 or frozen.get('run_id')!=d.name or not frozen.get('frames') or
            frozen.get('associated')!=frozen.get('retained') or frozen.get('associated')!=len(frozen['frames']) or
            terminal.get('schema')!=1 or terminal.get('run_id')!=d.name or terminal.get('sample')!='terminal'
            or not all(isinstance(terminal.get(k),list) for k in ('entity_links','global_entities','inferred_memberships'))):
        raise ValueError('Missing or incorrect frozen terminal identity snapshot')
    return terminal


def object_inventory(cohort,snapshot,ids):
    # Explicitly require an effective edge AND canonical membership. A
    # historic decision still retained in a paused/invalid graph is not a match.
    kept=[e for e in snapshot['entity_links'] if e.get('state')=='accepted' and
          all(e.get(k) is True for k in ('active','alignment_valid','compatible_current'))]
    snap=dict(snapshot,entity_links=kept)
    score=score_cohort(cohort,entity_ids=ids,identity_snapshot=snap)['collaborative']
    votes=endpoint_votes(cohort,cohort['rows'],ids)
    summary=summarize(cohort,snap,ids,True,scored=score,known_votes=votes)
    group={m['id']:g['id'] for g in snap['global_entities'] for m in g['members']}
    edges={e['id']:e for e in kept}; canonical=defaultdict(set); mistaken=defaultdict(set); mixed=defaultdict(set)
    mixed_ids={r['link'] for r in summary['mixed']}
    effective={};support={}
    for row in score['link_results']:
        lid=row['link'];a,b=edges[lid]['members'];gid=group[a]
        if gid!=group[b]:raise ValueError('Link not in advertised shared group')
        effective.update({a:gid,b:gid})
        support[lid]=dict(canonical_id=gid,outcome=row['outcome'],endpoint_majorities=row['truth'],
            retained_known_point_votes={u:dict(votes[u].most_common()) for u in (a,b)})
        for name in set(row['truth'])-{None,BACKGROUND}:
            if row['outcome']=='correct':canonical[name].add(gid)
            elif row['outcome']=='wrong':mistaken[name].add(gid)
            if lid in mixed_ids:mixed[name].add(gid)
    role=lambda n:'wall' if n.startswith('architecture/wall/') else 'floor' if n.startswith('architecture/floor/') else 'furnishing'
    objects={n:dict(role=role(n),correct_shared_id=bool(canonical[n]),canonical_ids=sorted(canonical[n]),
                    wrong_ids=sorted(mistaken[n]),mixed_ids=sorted(mixed[n])) for n in score['shared_visible_names']}
    classified=defaultdict(set);owned=defaultdict(set);tracks=defaultdict(lambda:defaultdict(set))
    for r in cohort['rows']:
        n,robot,fid=r['truth'],r['robot'],r['frame']
        if n not in objects or n not in cohort['visibility'][robot].get(fid,set()):continue
        classified[n,robot].add(fid)
        eid=ids.get((fid,r['raw_sid']),r['raw_eid'])
        if eid is not None:
            owned[n,robot].add(fid);tracks[n,robot][(r['session'],str(eid))].add(fid)
    for n,obj in objects.items():
        obj['source_support']={r:dict(visible_captures=sum(n in labels for labels in vis.values()),
            classified_segment_captures=len(classified[n,r]),locally_owned_captures=len(owned[n,r]),
            local_ids_with_support=len(tracks[n,r]),best_single_id_captures=max(map(len,tracks[n,r].values()),default=0))
            for r,vis in sorted(cohort['visibility'].items())}
    by_role={k:dict(jointly_visible=sum(o['role']==k for o in objects.values()),correct=sum(
        o['role']==k and o['correct_shared_id'] for o in objects.values())) for k in ('wall','floor','furnishing')}
    duplicates={n:sorted(g) for n,g in canonical.items() if len(g)>1}
    report=dict(by_role=by_role,objects=objects,duplicate_confirmed_ids=duplicates,effective_link_support=support,
                excess_confirmed_ids=sum(len(g)-1 for g in duplicates.values()),**summary)
    return report,effective


def original_camera(d,frames,fid):
    import numpy as np
    from collab_camera_archive import load_archive
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+d.name)/'evidence'
    with np.load(folder/('frame-'+fid+'.npz'),allow_pickle=False) as z:
        f=json.loads(str(z['metadata'].item()));load_archive(f,z)
        if (f['id'],f['robot_id'],f['stamp_ns'])!=(fid,frames[fid]['robot'],frames[fid]['stamp_ns']):
            raise ValueError('Archival render capture identity mismatch')
        for k in ('rgb','depth','K','T_local_camera','T_camera_base'):
            if k in z:f[k]=z[k]
        for j,s in enumerate(f['surfaces']):s['points_camera']=z[f's{j}_points_camera']
        return f


def raster_table(frame,raster,effective):
    """Resolve actual local labels on THIS raster, even if a native track had no
    surviving 3-D surface on this particular capture. A local label with no
    effective edge stays local. Never transfer an inferred surface owner to pixels."""
    import numpy as np
    if raster is None:return {}
    if (raster.robot_id,raster.session_id,raster.stamp_ns)!=(frame['robot_id'],frame['session_id'],
            frame.get('rgb_stamp_ns') or frame['stamp_ns']):raise ValueError('Ownership is not this capture')
    local=set(raster.local_ids or (str(x) for x in np.unique(raster.owners) if x>0))
    local.update(raster.mask_ids)
    return {s:g for s in local if (g:=effective.get(uid('entity',raster.robot_id,raster.session_id,s)))}


def camera_judge_grid(frame,raster,judge,T):
    """GT is rendered on native optical pixels (0,0),(s,0),...; never resize labels."""
    import numpy as np
    from collab_shared_projection import projection_step
    depth=frame['depth'];step=projection_step(depth.shape);stride=4*step
    if frame['rgb'].shape[:2]!=depth.shape or (raster is not None and raster.owners.shape!=depth[::step,::step].shape):
        raise ValueError('Archive raster not registered to native origin/stride')
    labels=judge.label(depth,frame['K'],np.asarray(T),stride=stride)
    if labels.shape!=depth[::stride,::stride].shape:raise ValueError('Incorrect truth sample grid')
    return labels,dict(native_height=depth.shape[0],native_width=depth.shape[1],raster_step=step,
        judge_stride=stride,sample_origin_xy=[0,0],sample_height=labels.shape[0],sample_width=labels.shape[1],
        known_samples=int((labels>=0).sum()),void_samples=int((labels<0).sum()))


def camera_pixels(raster,table,labels,instances,targets):
    """Count rendered membership pixels (not JPEG overlays/text), excluding GT void from IoU."""
    import numpy as np
    from collab_shared_projection import _label_styles
    inv={v:k for k,v in instances.items()};labnames={**instances,0:BACKGROUND}
    if raster is not None:
        _,idx,_,styles=_label_styles(raster,table);idx=idx[::4,::4]
        if idx.shape!=labels.shape:raise ValueError('Truth/ownership samples have different coordinates')
    result={}
    for name,gids in targets.items():
        mask=(np.array([bool(s and s[2] in gids) for s in styles])[idx] if raster is not None
              else np.zeros(labels.shape,bool))
        truth=labels==inv[name];known=labels>=0;tp=int((mask&truth).sum())
        gt=int(truth.sum());count=int((mask&known).sum())
        wrong,nums=np.unique(labels[mask&known&~truth],return_counts=True)
        result[name]=dict(displayed_correct=tp,truth_visible=gt,displayed_known=count,displayed_void=int((mask&~known).sum()),
            wrong_known={labnames[k]:int(v) for k,v in zip(wrong,nums)},iou_on_known=round(tp/(gt+count-tp),4) if gt+count>tp else None,
            truth_coverage=round(tp/gt,4) if gt else None,precision_on_known=round(tp/count,4) if count else None)
    return result


def grade_camera(frame,fr,effective,judge,targets,observer=None):
    from collab_camera_archive import FIELD,EXACT
    from collab_shared_projection import projection_from_keyframe
    raster=projection_from_keyframe(frame,0.)
    labels,grid=camera_judge_grid(frame,raster,judge,fr['T_world_camera'])
    table=raster_table(frame,raster,effective)
    measured=camera_pixels(raster,table,labels,judge.instances,targets)
    if observer is not None and raster is not None and raster.evidence_kind==EXACT:
        observer.add(frame['id'],frame,raster,table,labels,judge.instances)
    legacy=None
    if raster is not None and raster.evidence_kind==EXACT:
        # Remove only the optional display bytes; keep identical camera,
        # estimates, surfaces, canonical graph, truth labels and sample locations.
        sparse=projection_from_keyframe({k:v for k,v in frame.items() if k!=FIELD},0.)
        if sparse is not None and sparse.owners.shape!=raster.owners.shape:raise ValueError('Counterfactual grid changed')
        legacy=camera_pixels(sparse,raster_table(frame,sparse,effective),labels,judge.instances,targets)
    return measured,legacy,grid,raster.evidence_kind if raster is not None else 'no_recorded_pixels'


def meeting_pair(windows,frames,phase):
    valid=[w for w in windows if w.get('id')==phase and w.get('kind')=='rendezvous' and w.get('completed') is True and
           type(w.get('start_ns'))==int and type(w.get('end_ns'))==int and w['end_ns']>=w['start_ns']]
    if len(valid)!=1:raise ValueError('Incomplete or unknown rendezvous '+phase)
    w=valid[0];mid=(w['start_ns']+w['end_ns'])//2;by=defaultdict(list)
    for fid,f in frames.items():
        if w['start_ns']<=f['stamp_ns']<=w['end_ns']:by[f['robot']].append((abs(f['stamp_ns']-mid),fid))
    if len(by)!=2:return None
    a,b=(min(by[r])[1] for r in sorted(by))
    return abs(frames[a]['stamp_ns']-frames[b]['stamp_ns']),a,b


def render_terminal_pair(d,frozen,cohort,effective,report,requested,out,phase=None):
    """Choose an illustration *after* scoring. Only actual raster IDs qualify."""
    import cv2
    import numpy as np
    from functools import lru_cache
    from heapq import nsmallest
    from collab_shared_projection import projection_from_keyframe,render_shared_projection_with_ids
    candidates=defaultdict(set)
    for row in cohort['rows']:
        eid=row['raw_eid']
        if eid is None:continue  # not a capture-time pixel owner
        gid=effective.get(uid('entity',row['robot'],row['session'],str(eid)))
        if gid:
            candidates[row['frame']].add(gid)
    allowed={g for o in report['objects'].values() for g in o['canonical_ids']}
    needed=[]
    for name in requested:
        if name not in report['objects']:raise ValueError('Unknown or not jointly visible: '+name)
        chosen=set(report['objects'][name]['canonical_ids'])
        if not chosen and not phase:return dict(status='no_confirmed_shared_id',object=name)
        needed.append(chosen)
    frames=frozen['frames']
    # A full capture raster can contain a still-valid native ID even when no
    # sparse 3-D fragment of it was kept in this frame. Include actual owners
    # in the shortlist; the rendered-pair validation below remains mandatory.
    from zipfile import ZipFile
    from collab_camera_archive import FIELD,decode
    folder=APP/'.runtime'/'collaboration'/('benchmark-'+d.name)/'evidence'
    for fid in (() if phase else frames):
        with ZipFile(folder/('frame-'+fid+'.npz')) as z:
            if FIELD+'.npy' not in z.namelist():continue
        f=original_camera(d,frames,fid);raster=decode(f,0.)
        candidates[fid].update(raster_table(f,raster,effective).values())
    def options():
        for a,ga in candidates.items():
            for b,gb in candidates.items():
                if frames[a]['robot']>=frames[b]['robot']:continue
                common=ga&gb&allowed
                if not common or any(not(common&g) for g in needed):continue
                gap=abs(frames[a]['stamp_ns']-frames[b]['stamp_ns'])
                yield -len(common),gap,a,b
    @lru_cache(maxsize=16)
    def render(fid):
        f=original_camera(d,frames,fid);raster=projection_from_keyframe(f,0.)
        if raster is None:return None,set()
        data,gids,_=render_shared_projection_with_ids(raster,raster_table(f,raster,effective))
        return data,set(gids)
    if phase:
        chosen=meeting_pair(json.loads((d/'route.json').read_bytes()).get('windows',[]),frames,phase)
        if chosen is None:return dict(status='missing_capture_in_hold',phase=phase)
        shortlist=[(0,*chosen)]
    else:shortlist=nsmallest(129,options())
    for _,gap,a,b in shortlist[:128]:
        left,lids=render(a);right,rids=render(b);common=lids&rids&allowed
        if phase and (not left or not right):return dict(status='missing_raster_in_hold',phase=phase,frames=[a,b])
        if not phase and (not common or any(not(common&g) for g in needed)):continue
        imgs=[]
        for fid,jpeg in ((a,left),(b,right)):
            image=cv2.imdecode(np.frombuffer(jpeg,np.uint8),cv2.IMREAD_COLOR)
            title=np.full((32,image.shape[1],3),24,np.uint8)
            cv2.putText(title,frames[fid]['robot']+' / '+fid,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.58,(245,245,245),1,cv2.LINE_AA)
            imgs.append(np.vstack((title,image)))
        ok,encoded=cv2.imencode('.jpg',np.hstack(imgs),[cv2.IMWRITE_JPEG_QUALITY,89])
        if not ok:raise ValueError('Could not encode paired evidence')
        # Independent judge now samples the actual DISPLAYED raster. It does
        # not choose the captures or determine which pixels get painted.
        from object_truth import ObjectTruth
        judge=ObjectTruth.from_sdf(d/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
        names=sorted(n for n,o in report['objects'].items() if common.intersection(o['canonical_ids']))
        pixels={};raster_kind={};sparse_control={};grids={}
        targets={n:set(report['objects'][n]['canonical_ids']) for n in names}
        if phase:targets.update({n:set(report['objects'][n]['canonical_ids']) for n in requested})
        for fid in (a,b):
            frame=original_camera(d,frames,fid);r=frame['robot_id']
            pixels[r],sp,grids[r],raster_kind[r]=grade_camera(frame,frames[fid],effective,judge,targets)
            if sp is not None:sparse_control[r]=sp
        with out.open('xb') as f:f.write(encoded.tobytes())
        return dict(status='rendered',filename=out.name,frames=[a,b],capture_gap_s=round(gap/1e9,3),
                    common_visible_correct_ids=sorted(common),
                    all_common_rendered_ids=sorted(lids&rids),
                    attribution='Per-object IoU counts IDs credited to that physical instance by the source-surface judge. An uncredited group may still visibly paint the object; see independent_camera_ids.raw_pair_votes for all actual IDs.',
                    selection='nearest captured view per rover to scheduled hold midpoint' if phase else 'positive illustration',
                    phase=phase,names=names,raster_kind=raster_kind,displayed_instance_pixels=pixels,judge_grid=grids,
                    sparse_counterfactual_same_captures=sparse_control)
    return dict(status='render_budget_exhausted' if len(shortlist)>128 else 'no_pair_displays_requested_ids',requested=requested)


def camera_cohort(d,frozen,effective,report,pair_ids=()):
    """Paired pixel study on *all* frozen captures with exact ownership available.

    Both arms have the same graph. This isolates the display representation, not
    association quality; callers still see the original object/link results.
    """
    from object_truth import ObjectTruth
    from statistics import median
    from collab_camera_archive import FIELD,MAX_PACKET
    from camera_id_agreement import CameraIdAudit,POLICY
    if len(frozen['frames'])>POLICY['max_captures']:
        return dict(status='unavailable_capture_bound',total_captures=len(frozen['frames']),matched_captures=0)
    judge=ObjectTruth.from_sdf(d/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    objects=report['objects'];owners=defaultdict(set)
    for n,o in objects.items():
        for g in o['canonical_ids']:owners[g].add(n)
    targets={n:{g for g in o['canonical_ids'] if owners[g]=={n}} for n,o in objects.items()}
    kinds=Counter();by=defaultdict(lambda:defaultdict(Counter));spill=defaultdict(lambda:defaultdict(Counter));sizes=[]
    keys=('displayed_correct','truth_visible','displayed_known','displayed_void')
    audit=CameraIdAudit(objects,pair_ids=pair_ids)
    for fid,fr in sorted(frozen['frames'].items()):
        frame=original_camera(d,frozen['frames'],fid);primary,sparse,grid,kind=grade_camera(frame,fr,effective,judge,targets,audit)
        kinds[kind]+=1
        if sparse is None:continue
        sizes.append(len(frame[FIELD]))
        for arm,res in [('exact',primary),('sparse',sparse)]:
            for name,m in res.items():
                by[arm][name].update({k:m[k] for k in keys})
                spill[arm][name].update(m['wrong_known'])
    def result(counts):
        tp=counts['displayed_correct'];gt=counts['truth_visible'];pred=counts['displayed_known'];union=gt+pred-tp
        return dict(counts,iou_on_known=round(tp/union,5) if union else None,
                    truth_coverage=round(tp/gt,5) if gt else None,precision_on_known=round(tp/pred,5) if pred else None)
    groups={'all_jointly_visible':set(objects),'with_correct_shared_id':{n for n in objects if targets[n]}}
    for role in ('floor','wall','furnishing'):
        groups[role]={n for n,o in objects.items() if o['role']==role}
        groups[role+'_with_correct_id']=groups[role]&groups['with_correct_shared_id']
    return dict(meaning='Same frozen RGB, depth, optical truth pixels, source session and final graph. Only display raster differs. Unknown/structure-only or multiply-named IDs not attributed to any named object; void outside IoU.',
                total_captures=len(frozen['frames']),matched_captures=kinds['capture_owners_v1'],raster_kinds=dict(kinds),
                packet_bytes=dict(total=sum(sizes),max=max(sizes,default=None),median=median(sizes) if sizes else None,limit=MAX_PACKET),
                independent_camera_ids=audit.report(len(frozen['frames'])),
                ambiguous_shared_ids={g:sorted(ns) for g,ns in owners.items() if len(ns)>1},
                groups={k:{arm:result(sum((by[arm][n] for n in ns),Counter()))
                           for arm in ('exact','sparse')} for k,ns in groups.items()} if kinds['capture_owners_v1'] else {},
                by_name={n:{arm:{**result(by[arm][n]),'wrong_known':dict(spill[arm][n])}
                            for arm in ('exact','sparse')} for n in sorted(targets)} if kinds['capture_owners_v1'] else {})


def actual_terminal(d,*,image=None,requested=(),all_camera_pixels=False,phase=None):
    d=Path(d).resolve();raw=(d/'probe-keyframe-truth.json').read_bytes();frozen=json.loads(raw)
    snap=terminal_snapshot(d,frozen)
    ids={(f,str(s)):str(e) for f,s,e in snap['inferred_memberships'] if e is not None}
    cohort=load_cohort(d,physical_surfaces=True,include_point_votes=True)
    if cohort['terminal_snapshot']!=snap:raise ValueError('Terminal snapshot changed while loading scored captures')
    report,members=object_inventory(cohort,snap,ids)
    result=dict(schema=1,run=d.name,kind='actual_frozen_terminal_shared_id_graph',captures=len(frozen['frames']),
                frozen_truth_sha256=hashlib.sha256(raw).hexdigest(),
                frame_ids_sha256=hashlib.sha256('\n'.join(sorted(frozen['frames'])).encode()).hexdigest(),
                meaning='Gazebo grades actual terminal canonical memberships on retained source surfaces. No graph rebuild, dense-scene shadow or ground-truth-driven assignment.',
                **report)
    if image:result['paired_render']=render_terminal_pair(d,frozen,cohort,members,report,requested,image,phase)
    if all_camera_pixels:result['same_capture_pixel_cohort']=camera_cohort(d,frozen,members,report,
        result.get('paired_render',{}).get('frames',[]))
    return result


def experiment(d):
    d=Path(d).resolve()
    frozen=json.loads((d/'probe-keyframe-truth.json').read_bytes())
    terminal=terminal_snapshot(d,frozen)
    backend,frames,_=load_inputs(d)
    count=sum(is_mask(s['local_id'],s['entity_id']) for f in frames for s in f['surfaces'])
    cfg=json.loads((APP/'.runtime'/'collaboration'/('benchmark-'+d.name)/'config.json').read_bytes())
    if not count and cfg.get('perception',{}).get('source_mask_tracks') is not True:
        raise ValueError('This recording predates source mask tracks; use the separate frozen-mask regeneration probe.')
    ids={(fid,str(sid)):str(eid) for fid,sid,eid in terminal['inferred_memberships'] if eid is not None}
    arms={'actual_terminal':(terminal,ids,True),**predict(backend,frames,d.name)}
    # The geometry oracle labels raw observations only AFTER all decisions.
    # Rasterize each capture just once across all four arms.
    cohort=load_cohort(d,physical_surfaces=True,include_point_votes=True)
    return dict(schema=1,run=d.name,captures=len(frames),recorded_mask_surface_observations=count,
                frame_ids_sha256=hashlib.sha256('\n'.join(sorted(f['id'] for f in frames)).encode()).hexdigest(),
                method=__doc__.strip(),mixed_definition='Either endpoint has a second distinct named instance with >=20% '
                'of all known retained-point votes. Audits the full local ID, not the exact witness pair; overlaps other outcomes.',
                results={mode:summarize(cohort,*inputs) for mode,inputs in arms.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('--terminal-only',action='store_true',help='Score the recorded terminal decisions only; do not recompute any links')
    p.add_argument('--output',type=Path,help='Fresh JSON path outside recordings')
    p.add_argument('--image',type=Path,help='Optional fresh JPEG of two archived frames with a common confirmed ID')
    p.add_argument('--all-camera-pixels',action='store_true',help='Grade exact vs sparse display on exactly the same truth pixels on all retained exact-mask captures')
    p.add_argument('--target',action='append',default=[],help='Require this object in both rendered cameras (repeatable; AFTER scoring only)')
    p.add_argument('--paired-phase',help='Choose a completed rendezvous midpoint irrespective of IDs; --target then grades the object even if it has no correct shared ID')
    args=p.parse_args()
    if (args.image or args.target or args.all_camera_pixels) and not args.terminal_only:p.error('Camera audit requires --terminal-only')
    if args.target and not args.image:p.error('--target requires --image')
    if args.paired_phase and not args.image:p.error('--paired-phase requires --image')
    for file in (args.image,args.output):
        if file and ('.runtime' in file.resolve().parts or file.exists()):p.error('Supply a fresh path outside recordings')
    if args.output and args.image and args.output.resolve()==args.image.resolve():p.error('Image and score need different paths')
    result=actual_terminal(args.run,image=args.image,requested=args.target,all_camera_pixels=args.all_camera_pixels,phase=args.paired_phase) if args.terminal_only else experiment(args.run)
    s=json.dumps(result,allow_nan=False,indent=2)+'\n'
    if args.output:
        with args.output.open('x') as f:f.write(s)
    else:print(s,end='')

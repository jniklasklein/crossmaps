"""Frozen RGB-D route (or suffix) replay of supplemental local object tracks.

Calls the real eSAM, DINO, MobileCLIP and optional measured RGB-D proposal
functions WITHOUT ROS or oracle inputs. The saved local E graph is never
mutated. After prediction, use Gazebo to audit individual witnessed pixel
depths, endpoint confusion and named shared objects on the identical frames.
"""
import argparse
import ast
from collections import Counter,defaultdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import MethodType,SimpleNamespace
import time
import numpy as np

from replay_part_links import load_inputs,score_arm
from replay_part_groups import graph,fresh_backend
from score_entities import load_cohort,POLICY,uid,surface_votes,classify,score_cohort
from collab_detail_regions import detail_regions
from collab_mask_tracks import SourceMaskTracks
from collab_part_appearance import attach_capture_dino,retained_support


def cache_arrays(file, **arrays):
    """Atomic opt-in scratch artifact; retain at most 64 MiB in this cache."""
    if file.exists():return
    limit=64*1024*1024
    used=sum(p.stat().st_size for p in file.parent.glob('*.npz'))
    if used>=limit:return
    with tempfile.NamedTemporaryFile(dir=file.parent,prefix='.mask-eval-',delete=False) as tmp:
        name=tmp.name
        try:
            np.savez_compressed(tmp,**arrays)
            if used+tmp.tell()<=limit:
                tmp.flush();os.replace(name,file)
        finally:
            if os.path.exists(name):os.unlink(name)


def frozen_models(settings):
    """Only inference methods are bound, never initialize a ROS node."""
    from part_cues import load_dense_dino
    from crossmaps_v2_node import CrossMapsNode
    from clip_inference import load_clip_for_inference
    import inspect
    os.environ['HF_HUB_OFFLINE']='1'
    node=load_dense_dino()
    # Only literal parameter declarations (then recorded user overrides), not
    # a launch: this helper creates no DDS endpoint or actuator.
    defaults={}
    for expr in ast.walk(ast.parse(inspect.getsource(CrossMapsNode))):
        if isinstance(expr,ast.Call) and getattr(expr.func,'attr',None)=='declare_parameter' and len(expr.args)==2:
            try:defaults[ast.literal_eval(expr.args[0])]=ast.literal_eval(expr.args[1])
            except (ValueError,SyntaxError):pass
    defaults.update(settings)
    node.get_parameter=lambda key:SimpleNamespace(value=defaults[key])
    node.get_logger=lambda:SimpleNamespace(info=lambda msg:None,warn=lambda msg:print(msg,flush=True))
    for method in ('init_esam','segment_esam_masks','make_esam_grid_prompts','filter_esam_masks',
                   'compute_dinov2_mask_embeddings','compute_mask_embeddings_batched','_clip_encode_pil_batch'):
        setattr(node,method,MethodType(getattr(CrossMapsNode,method),node))
    node.init_esam()
    if node.esam_model is None:raise RuntimeError('No eSAM')
    node.model,node.preprocess,_=load_clip_for_inference(settings['clip_model_name'],settings['clip_pretrained'],'cpu')
    return node


def render_witness(b,arm,frames,native,out):
    """Choose by current visible IDs, not by Gazebo names or scores."""
    import cv2
    from collab_shared_ids import shared_camera_ids
    from collab_shared_projection import add_mask_tracks,projection_from_keyframe,render_shared_projection_with_ids
    sessions={r:b.sessions[s]['session_id'] for r,s in b.robots.items()}
    # Terminal graph checkpoint can retain later unscored frames. Read the
    # same current-session/submap alignment bits as the production snapshot,
    # without fabricating those missing keyframes into this frozen cohort.
    robots=[]
    for r,s in b.robots.items():
        src=b.sessions[s]
        aligned=bool(src['submap_ids'] and b.submaps[src['submap_ids'][-1]]['aligned'])
        robots.append(dict(robot_id=r,session_id=src['session_id'],aligned=aligned,
                           alignment_state='confirmed' if aligned else 'unaligned'))
    snap=dict(robots=robots,global_entities=arm._entity_cache,entity_links=list(arm.entity_links.values()))
    table={r:shared_camera_ids(snap,r,s,sessions) for r,s in sessions.items()}
    targets={gid for t in table.values() for eid,gid in t.items() if eid.startswith('mask:')}
    if not targets:return {'reason':'no confirmed shared mask track'}
    candidates=defaultdict(list)
    for f in frames:
        fid=f['id'];r=f['robot_id'];w=f['depth'].shape[1]
        base=projection_from_keyframe(f,0)
        overlays=[(e,np.unpackbits(bits,axis=1,count=w).astype(bool)) for e,bits in native[fid].items()]
        proj=add_mask_tracks(base,overlays,f['depth'].shape)
        if proj is None:continue
        data,visible,_=render_shared_projection_with_ids(proj,table[r])
        if targets.intersection(visible):
            candidates[r].append((set(visible),f['stamp_ns'],fid,data))
    choice=max(((len(targets & a[0] & b[0]),len(a[0]&b[0]),a[1]+b[1],a,b)
               for a in candidates['rover_a'] for b in candidates['rover_b']),key=lambda row:row[:3],default=None)
    if not choice or not choice[0]:return {'reason':'no supplemental shared ID visible in both JPEGs'}
    panels=[]
    for robot,obs in zip(('rover_a','rover_b'),choice[-2:]):
        im=cv2.imdecode(np.frombuffer(obs[-1],np.uint8),cv2.IMREAD_COLOR);h,w=im.shape[:2]
        header=np.full((54,w,3),22,np.uint8)
        cv2.putText(header,'Offline replay: '+robot+'   '+obs[2],(12,34),
                    cv2.FONT_HERSHEY_SIMPLEX,.68,(235,235,235),1,cv2.LINE_AA)
        panels.extend([header,im])
    jpg=cv2.imencode('.jpg',np.vstack(panels),[cv2.IMWRITE_JPEG_QUALITY,90])[1]
    with out.open('xb') as stream:stream.write(jpg.tobytes())
    return dict(frames=[w[2] for w in choice[-2:]],shared_mask_ids_in_both=sorted(targets & choice[-1][0] & choice[-2][0]))


def audit_mask_candidates(arm,owners):
    """Explain abstentions of the exact fixed-suffix matcher, after prediction.

    Compare only actual partial/complete certificates within the production
    broad budget. Names describe already made decisions; never return edges.
    """
    from collab_object_certificates import _budgeted_pairs,_observation,_matches,_sim,_photo_distance,_duplicate_patch
    ent=arm._entity_evidence(); obs=defaultdict(list); matches=defaultdict(list)
    for eid,e in ent.items():
        for fid in e['frames'][:5]:
            f=arm.keyframes[fid];sm=arm.submaps[f['submap_id']]
            ss=[s for s in f['surfaces'] if s.get('entity_id')==e['local_id'] and s['quality']>=.3]
            if not sm['aligned']:continue
            o=_observation(f,eid,ss,sm['T_world_submap']@f['T_submap_camera'])
            if o is not None:obs[eid].append(o)
    def same_capture_rivals(x):
        rows=[]
        for eid,e in ent.items():
            if (e['robot_id']!=ent[x]['robot_id'] or e['local_id'].startswith('mask:')
                    or owners.get(eid)!=owners.get(x) or not owners.get(x)):continue
            common=[]
            for a in obs[eid]:
                for b in obs[x]:
                    if a['fid']!=b['fid']:continue
                    delta=a['pts'][:,None]-b['pts'];square=np.einsum('ijk,ijk->ij',delta,delta)
                    rr=[]
                    for l,r,sd in ((a,b,square),(b,a,square.T)):
                        ni=sd.argmin(1);sel=sd[np.arange(len(ni)),ni]<.04**2
                        sel&=_photo_distance(l['cols'],r['cols'][ni])<24
                        rr.append([round(float(sel.mean()),2),int(sel.sum())])
                    common.append([a['fid'],round(_sim(a['dino'],b['dino']),2),*rr])
            if common:rows.append({'local':e['local_id'],'duplicate':bool(_duplicate_patch(obs[eid],obs[x])),
                                    'native_then_mask':common})
        return rows
    for a,b in _budgeted_pairs(obs,ent,1200):
        w=_matches(a,b)
        if w is not None:matches[a['uid'],b['uid']].append(w)
    rivals=defaultdict(list)
    for pair,ws in matches.items():
        for eid in pair:rivals[eid].append((max(w['score'] for w in ws),pair))
    reported={}
    for pair,ws in matches.items():
        name=owners.get(pair[0]);other=owners.get(pair[1])
        if not name or name!=other or not any(ent[e]['local_id'].startswith('mask:') for e in pair):continue
        strong=[w for w in ws if w['overlap']>=.50 and max(w['coverages'])>=.60]
        independent=any(all(k!=j and arm.keyframes[k]['stamp_ns']!=arm.keyframes[j]['stamp_ns']
                    for k,j in zip(a['frames'],b['frames'])) and
                    any(arm._distinct_views(arm.keyframes[k],arm.keyframes[j]) for k,j in zip(a['frames'],b['frames']))
                    for i,a in enumerate(strong) for b in strong[:i])
        top=max(w['score'] for w in ws)
        margin=min(top-max([0.]+[score for score,p in rivals[eid] if p!=pair]) for eid in pair)
        row=dict(ids={ent[e]['robot_id']:ent[e]['local_id'] for e in pair},matches=len(ws),
                 strong=len(strong),independent=independent,mutual_margin=round(margin,3))
        if margin<.075:row['source_native_rivals']={ent[e]['robot_id']:same_capture_rivals(e) for e in pair
                                                    if ent[e]['local_id'].startswith('mask:')}
        reported.setdefault(name,[]).append(row)
    return reported


def evaluate(d,tail,detail_budget=10,cache=None,image=None,audit=False):
    b,frames,_=load_inputs(d)
    app=d.parents[3]/'crossmaps_dino_experimental'
    cfg=json.loads((app/'.runtime'/'collaboration'/('benchmark-'+d.name)/'config.json').read_bytes())
    if (cfg.get('perception',{}).get('source_mask_tracks') is True or
            any(str(s.get('entity_id')).startswith('mask:') or str(s['local_id']).startswith('maskseg:')
                for f in frames for s in f['surfaces'])):
        raise ValueError('Source mask tracks already enabled or recorded; use score_recorded_shared_ids.py instead of regenerating them.')
    if tail:frames=frames[-tail:]
    model=dense_model=None
    tracks={};extras={};out_masks={};native={};tic=time.perf_counter()
    for i,f in enumerate(frames):
        key=(f['robot_id'],f['session_id'])
        tracker=tracks.setdefault(key,SourceMaskTracks())
        bgr=f['rgb'];rgb=bgr[:,:,::-1].copy();depth=f['depth']
        file=cache/f'{d.name}-{detail_budget}-{f["id"]}.npz' if cache is not None else None
        dense=None
        if file is not None and file.is_file():
            with np.load(file,allow_pickle=False) as source:
                ms=np.unpackbits(source['bits'],axis=-1,count=depth.shape[1]).astype(bool)
                dino,q,clip=source['dino'],source['quality'],source['clip']
        else:
            if model is None:model=frozen_models(cfg['perception']['parameters'])
            ms,_=model.segment_esam_masks(rgb)
            more,_=detail_regions(bgr,depth,ms,detail_budget)
            ms=[*ms,*more]
            dense=model.encode(rgb)
            dino,q=model.compute_dinov2_mask_embeddings(ms,dense,return_quality=True)
            dino=dino[:,:dense['features'].shape[2]]
            clip=model.compute_mask_embeddings_batched(rgb,ms)
            if file is not None:
                cache_arrays(file,bits=np.packbits(ms,axis=-1),dino=dino,quality=q,clip=clip)
        extras[f['id']],overlay=tracker.observe(stamp_ns=f['stamp_ns'],bgr=bgr,depth=depth,K=f['K'],
               T_local_camera=f['T_local_camera'],masks=ms,dino=dino,
               clip=clip,quality=q,existing_surfaces=f['surfaces'])
        patches=extras[f['id']]
        if patches and cfg['perception'].get('record_capture_dino',False):
            capfile=None
            if file is not None:
                # An ID/capture alone is insufficient: policy changes can move
                # part boundaries and also change which IDs fit the top-64 cap.
                digest=hashlib.sha256()
                for s in patches:
                    digest.update(s['local_id'].encode());digest.update(np.float32(s['quality']).tobytes())
                    digest.update(s['points_camera'].tobytes())
                capfile=file.with_suffix('.'+digest.hexdigest()[:20]+'.npz')
            if capfile is not None and capfile.exists():
                with np.load(capfile,allow_pickle=False) as cc:
                    for i,s in enumerate(patches):
                        if str(i) in cc:s['capture_dino']=cc[str(i)]
            else:
                if dense is None:
                    from part_cues import load_dense_dino
                    if dense_model is None:dense_model=load_dense_dino()
                    dense=dense_model.encode(rgb)
                # Reproduce global descriptor cap including original surfaces.
                attach_capture_dino([*[dict(s) for s in f['surfaces']],*patches],dense,f['K'])
                if capfile is not None:
                    cache_arrays(capfile,**{str(i):s['capture_dino'] for i,s in enumerate(patches) if 'capture_dino' in s})
        for s in extras[f['id']]:
            s['points_camera']=retained_support(s['points_camera'])
        # Freeze the exact pixels to be judged on the same grid as oracle.
        out_masks[f['id']]={eid:np.flatnonzero(mask[::4,::4]) for eid,mask in overlay}
        if image is not None:native[f['id']]={eid:np.packbits(mask,axis=1) for eid,mask in overlay}
        if i%10==0:print(f'Inference {i+1}/{len(frames)}',flush=True)
    arms={}
    for name in ('baseline','supplement'):
        arm=fresh_backend(b);arm.config=dict(arm.config,entity_view_diversity=True,object_rgbd_certificates=True)
        arm.keyframes={f['id']:dict(f,surfaces=f['surfaces']+(extras[f['id']] if name=='supplement' else [])) for f in frames}
        arm._update_entities()
        arms[name]=(arm.inferred_memberships,graph(arm,d.name,name))
    photo=render_witness(b,arm,frames,native,image) if image is not None else None
    model_s=time.perf_counter()-tic
    # Judge begins only after every pose, local ID and shared link is fixed.
    from object_truth import ObjectTruth
    scene=ObjectTruth.from_sdf(d/'world/crossmaps_lab.sdf',physical_surfaces=True)
    cohort=load_cohort(d,physical_surfaces=True)
    known=set(extras)
    cohort['rows']=[r for r in cohort['rows'] if r['frame'] in known]
    for field in ('visibility','prominent'):
        cohort[field]={r:{fid:v for fid,v in vv.items() if fid in known} for r,vv in cohort[field].items()}
    truth=json.loads((d/'probe-keyframe-truth.json').read_bytes())['frames']
    extra_rows=[];track_votes=defaultdict(Counter);pixel_votes=defaultdict(Counter)
    for f in frames:
        fid=f['id'];lbl=scene.label(f['depth'],f['K'],np.asarray(truth[fid]['T_world_camera']),stride=4)
        for s in extras[fid]:
            p=s['points_camera'];v=surface_votes(p,f['depth'],f['K'],lbl,scene.instances,4)
            label,kind=classify(v,len(p));ident=(f['robot_id'],s['entity_id'])
            track_votes[ident][label or '<unknown>']+=1
            tags,n=np.unique(lbl.ravel()[out_masks[fid][s['entity_id']]],return_counts=True)
            pixel_votes[ident].update({scene.instances.get(int(k),'<background>'):int(a) for k,a in zip(tags,n) if k>=0})
            extra_rows.append(dict(robot=f['robot_id'],frame=fid,segment=uid('segment',f['robot_id'],f['session_id'],s['local_id']),
                      raw_sid=s['local_id'],session=f['session_id'],raw_eid=s['entity_id'],truth=label,kind=kind))
    outputs={};gate_audit=None
    for name,(ids,snap) in arms.items():
        c=dict(cohort,rows=cohort['rows']+(extra_rows if name=='supplement' else []))
        outcomes=score_arm(c,ids,dict(snapshot=snap,elapsed_s=0))
        outputs[name]=outcomes['accepted']
        if audit and name=='supplement':
            votes=defaultdict(Counter)
            for s in c['rows']:
                eid=ids.get((s['frame'],s['raw_sid']),s['raw_eid'])
                if s['truth'] and eid is not None:
                    votes[uid('entity',s['robot'],s['session'],str(eid))][s['truth']]+=1
            owners={e:v.most_common(1)[0][0] for e,v in votes.items() if v.most_common(1)[0][1]>=.80*sum(v.values())}
            gate_audit=audit_mask_candidates(arm,owners)
    return dict(run=d.name,features='real eSAM + causal RGB-D detail proposals + same DINO/CLIP (CPU)',n=len(frames),
                elapsed_s=round(model_s,2),tracks=len(track_votes),rows=len(extra_rows),arms=outputs,photo=photo,gate_audit=gate_audit,
                tracks_per_robot={r:sum(1 for k in track_votes if k[0]==r) for r in ('rover_a','rover_b')},
                observations=[dict(source=list(k),captures=v,pixels=pixel_votes[k]) for k,v in track_votes.items()])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sim',type=Path);p.add_argument('--tail',type=int,default=0)
    p.add_argument('--detail-budget',type=int,default=10)
    p.add_argument('--cache',type=Path,help='Opt-in existing scratch directory for run-specific mask/feature arrays; use with bounded --tail only.')
    p.add_argument('--image',type=Path,help='New output JPEG; written only if a shared mask is visible on both.')
    p.add_argument('--audit',action='store_true',help='Explain eligible competing mask-track candidates after decisions.')
    args=p.parse_args()
    if args.cache is not None and not(args.cache.is_dir() and '.runtime' not in args.cache.resolve().parts and 0<args.tail<=128):
        p.error('cache requires existing scratch directory outside recordings and bounded --tail 1–128')
    if args.image and (args.image.exists() or '.runtime' in args.image.resolve().parts or not 1<=args.tail<=64):
        p.error('Rendering requires bounded --tail and a new output outside recordings.')
    print(json.dumps(evaluate(args.sim.resolve(),args.tail,args.detail_budget,args.cache,args.image,args.audit)),flush=True)

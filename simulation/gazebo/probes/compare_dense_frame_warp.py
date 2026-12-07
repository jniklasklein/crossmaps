"""Paired offline A/B of current measured owner recovery on an isolated Gazebo clip.

Run with the ROS Python and --config set to the maze coordinator profile.
Each raw frame goes through the *actual* local mapper once. Native outputs
are the control and the unchanged input to the causal, opt-in postprocessor.
Scoring runs after both arms are frozen; it never consults world poses or
truth to seed, align, segment or associate. Does not launch a coordinator,
subscribe to rover topics, start a simulator, or open a map store.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np

APP = Path(__file__).resolve().parents[3] / "crossmaps_dino_experimental"
sys.path.insert(0, str(APP))


def quantiles(values):
    a = np.asarray(values, float)
    return {f"p{q}": float(np.percentile(a, q)) if a.size else None for q in (50, 95)}


def sample_rows(frame, inferred, step=4):
    """Only original numeric source segments with measured coordinates; no display fill."""
    from warp_measured_owners import _geometry, _support
    z, k = _geometry(frame, step)
    native = frame['surfaces']
    if len(native) != len(inferred):
        raise ValueError("Treatment must not create source measurements")
    # Each scoring site has at most one segment. Disputed sites are not votes.
    seg = np.zeros(z.size, np.int32)
    rows = [(0, 0, None)]
    edit_support = []
    for s, w in zip(native, inferred):
        sid = str(s['local_id'])
        if sid != str(w['local_id']):
            raise ValueError("Treatment reordered source evidence")
        if not sid.isdecimal():
            continue
        before, after = s.get('entity_id'), w.get('entity_id')
        if any(v is not None and not str(v).isdecimal() for v in (before, after)):
            continue
        if before is not None and before != after:
            raise ValueError("Treatment replaced existing identity")
        ix = _support(s, k, z)
        if before != after:
            edit_support.append((sid, int(after), ix))
        i = len(rows)
        seg[ix] = np.where(seg[ix] == 0, i, -1)
        # +1 distinguishes a legitimate local E0 from missing ownership.
        rows.append((0 if before is None else int(before)+1,
                     0 if after is None else int(after)+1, sid))
    seg = np.maximum(seg, 0)
    lut = np.array([r[:2] for r in rows], dtype=np.int64)
    ix = np.flatnonzero(seg)
    vals = lut[seg[ix]]
    edits = [(sid, n-1) for b, n, sid in rows if b != n]
    return ix, vals, edits, edit_support


def predict(directory, manifest, config_path, step, max_gap_s, rasters=None):
    import rclpy
    import torch
    from collab_config import load_config
    from collab_perception import PerceptionFleet
    from warp_measured_owners import MeasuredOwnerWarp

    config = load_config(config_path)
    if any(r.get('camera_relay', {}).get('mode') != 'off' for r in config['robots']):
        raise ValueError("Expected the simulator profile with no camera relays")
    cache = Path(torch.hub.get_dir()) / "facebookresearch_dinov2_main"
    if not cache.is_dir():
        raise FileNotFoundError(f"Missing local DINO repository: {cache}")
    config['perception']['parameters'].update(dinov2_local_repo=str(cache), dinov2_allow_download=False)
    ordered = sorted((int(row['stamp_ns']), robot, seq, row['path'])
        for robot, items in manifest['robots'].items() for seq, row in enumerate(items, 1))
    if len({(robot, stamp) for stamp, robot, _, _ in ordered}) != len(ordered):
        raise ValueError("Duplicate captured input")
    rclpy.init(args=[], domain_id=97)
    fleet = PerceptionFleet(config)
    warp = MeasuredOwnerWarp(max_gap_s=max_gap_s, step=step)
    result, samples, started = [], [], time.perf_counter()
    session = lambda r: f'dense-replay-{r}'
    try:
        nodes = {r: fleet._get_node(r, session(r)) for r in manifest['robots']}
        device = str(next(iter(nodes.values())).device)
        if not all(n.model is not None and n.esam_model is not None and n.dinov2_model is not None
                   and n.model is fleet._models['model'] and n.esam_model is fleet._models['esam_model']
                   and n.dinov2_model is fleet._models['dinov2_model'] for n in nodes.values()):
            raise RuntimeError("The live production models did not load or were not shared")
        init_ms = 1000 * (time.perf_counter()-started)
        def sync():
            if device == 'mps': torch.mps.synchronize()
            elif device.startswith('cuda'): torch.cuda.synchronize()
        for stamp, robot, seq, rel in ordered:
            with np.load(directory/rel, allow_pickle=False) as data:
                if int(data['stamp_ns']) != stamp: raise ValueError('Capture stamp mismatch')
                frame = {k: data[k] for k in ('depth', 'K', 'T_local_camera')}
                frame['rgb'] = data['bgr']
            T_base_camera = np.asarray(manifest['T_base_camera'][robot], float)
            frame.update(robot_id=robot, session_id=session(robot), seq=seq, stamp_ns=stamp,
                         calibration_id='clip_'+hashlib.sha256(frame['K'].tobytes()).hexdigest()[:16],
                         T_camera_base=np.linalg.inv(T_base_camera))
            sync(); start = time.perf_counter()
            f = fleet.process(frame)
            sync(); native_ms = 1000 * (time.perf_counter()-start)
            obs = dict(robot=robot, stamp_ns=stamp, seq=seq, accepted=bool(f['integration_allowed']),
                       native_ms=native_ms, mask_count=int(f['mask_count']), timings_ms=f['timings_ms'],
                       pose_state=f['pose_quality']['status'])
            if f['integration_allowed'] and not frame.get('preview_only'):
                start = time.perf_counter()
                proj = getattr(nodes[robot], 'last_segment_projection_context', None)
                masks = None
                if proj is not None:
                    ctx, header = proj
                    t = header.stamp
                    if int(t.sec)*10**9 + int(t.nanosec) == stamp and ctx.get('observation_seq') == seq:
                        masks = [m for m in ctx.get('masks', []) if m is not None and m.dtype == bool
                                 and m.shape == frame['depth'].shape]
                # Extra RGB-D proposals are appended after native eSAM masks.
                if masks and f.get('rgbd_detail_count',0):
                    masks = masks[:int(f['mask_count'])-int(f['rgbd_detail_count'])]
                warped, diag = warp.observe(dict(f, _proposal_masks=masks))
                warp_ms = 1000 * (time.perf_counter()-start)
                ix, vals, edits, edit_support = sample_rows(f, warped['surfaces'], step=4)
                obs.update(warp_ms=warp_ms, paired_ms=native_ms + warp_ms, warp=diag, edits=edits,
                           native_numeric_rows=sum(str(s['local_id']).isdecimal() for s in f['surfaces']),
                           raw_esam_masks=0 if masks is None else len(masks))
                samples.append((ix, vals))
            else:
                obs.update(warp_ms=0., paired_ms=native_ms)
                samples.append((np.empty(0,np.intp), np.empty((0,2),np.int64)))
            if rasters:
                # Optional audit copy only; never used to assign measured owners.
                pv = fleet.shared_projection(robot, session(robot))
                if f['integration_allowed'] and pv is not None and pv.stamp_ns == stamp:
                    nr = rasters/robot
                    nr.mkdir(exist_ok=True)
                    sites, paired_values = samples[-1]
                    np.savez_compressed(nr/f'{stamp}.npz', owners=pv.owners[::4,::4],
                        local_ids=np.asarray(pv.local_ids,dtype=str), K=frame['K'],
                        T_local_camera=f['T_local_camera'], shape=np.array(frame['depth'].shape),
                        calibration_id=frame['calibration_id'], stamp_ns=np.int64(stamp),
                        processing_ms=native_ms, measured_flat_ix=sites.astype(np.int32),
                        measured_numeric_owner_plus_one=paired_values,
                        edited_sids=np.array([v[0] for v in edit_support],dtype=str),
                        edited_owners=np.array([v[1] for v in edit_support],dtype=np.int32),
                        edited_offsets=np.cumsum([0]+[len(v[2]) for v in edit_support]),
                        edited_flat_ix=np.concatenate([np.empty(0,np.int32)]+
                            [v[2].astype(np.int32) for v in edit_support]))
            result.append(obs)
            if len(result) % 8 == 0:
                print(f"Dense paired postprocessing: {len(result)}/{len(ordered)}", file=sys.stderr, flush=True)
    finally:
        fleet.close()
        rclpy.shutdown()
    return result, samples, dict(device=device, shared_neural_models=True, model_load_ms=init_ms,
                                 config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest())


def dominant(ids, min_pixels=6, min_purity=.60):
    owned = ids[ids>0]
    if not len(owned): return 0
    names, counts = np.unique(owned, return_counts=True)
    best = int(counts.argmax())
    return int(names[best]) if counts[best] >= max(min_pixels, min_purity*len(ids)) else 0


def score(directory, manifest, records, samples):
    groups = {name:[Counter(),Counter()] for name in ('all','furnishings','architecture')}
    by_name, prior, known, added = defaultdict(lambda:[Counter(),Counter()]), {}, {}, Counter()
    neighbor = [Counter(), Counter()]
    names = {int(k):v for k,v in manifest['evaluation']['instances'].items()}
    names_inv = {v:k for k,v in names.items()}
    if manifest['evaluation']['stride'] != 4:
        raise ValueError("Truth raster does not match the fixed scoring grid")
    for obs, (ix, vals) in zip(records, samples):
        robot, stamp = obs['robot'], obs['stamp_ns']
        with np.load(directory/'evaluation'/robot/f'{stamp}.npz', allow_pickle=False) as data:
            labels = data['labels'].reshape(-1)
        at_points = labels[ix]
        # Judge new bindings against the immediately preceding NATIVE measurement,
        # not future map state or the treatment's own labels.
        new = (vals[:,0]==0) & (vals[:,1]>0) & (at_points>0)
        old_truth = known.get(robot,{})
        for target in np.unique(vals[new,1]):
            truth = at_points[new & (vals[:,1]==target)]
            reference = old_truth.get(int(target),0)
            if reference:
                added['correct'] += int(np.sum(truth == reference))
                added['wrong'] += int(np.sum(truth != reference))
            else:
                added['reference_ambiguous_or_missing'] += len(truth)
        now = {}
        for target in np.unique(vals[:,0]):
            if target:
                gt = at_points[(vals[:,0]==target)&(at_points>0)]
                now[int(target)] = dominant(gt, min_purity=.8)
        if obs['accepted']:
            known[robot] = now
        present = np.bincount(labels[labels > 0].astype(int), minlength=max(names)+1)
        pot_winners=[[],[]]
        visible = set(np.flatnonzero(present>=12))
        for tid in visible:
            name=names[int(tid)]; role='architecture' if name.startswith('architecture/') else 'furnishings'
            take=(at_points==tid)
            for arm in (0,1):
                ids = vals[take,arm]
                eid = dominant(ids)
                key = (robot, name, arm)
                switched = bool(eid and prior.get(key) and prior[key] != eid)
                pairs = bool(eid and prior.get(key))
                prior[key] = eid
                count = dict(visible_object_frames=1, with_dominant_owner=int(bool(eid)),
                             identity_switches=int(switched), consecutive_identified_pairs=int(pairs),
                             truth_pixels=int(present[tid]), measured_pixels=len(ids), unknown_measured=int(np.sum(ids==0)))
                for tally in (groups['all'][arm], groups[role][arm], by_name[name][arm]):
                    tally.update(count)
                if name.startswith('tile_atrium/terracotta_'):
                    pot_winners[arm].append(eid)
        for key in list(prior):
            if key[0] == robot and names_inv[key[1]] not in visible:
                prior.pop(key)
        for arm,winners in enumerate(pot_winners):
            for i,a in enumerate(winners):
                for b in winners[i+1:]:
                    neighbor[arm]['jointly_visible_pot_pairs']+=1
                    neighbor[arm]['jointly_identified_pot_pairs']+=int(bool(a and b))
                    neighbor[arm]['same_dominant_id']+=int(bool(a and b and a==b))
    return dict(by_role=groups, objects=dict(sorted(by_name.items())),
                pot_pair_confusion=neighbor, newly_owned_measured_pixels_vs_previous_native_owner=added)


def rescore_saved(directory, manifest, records, rasters, explain_background=False):
    """Rejudge immutable treatment vs control site IDs; never load ROS or model weights."""
    audit = Counter()
    edit_rows = []
    samples = []
    visual_names = Counter()
    visual_render = None
    if explain_background:
        # Diagnostic only: label individual SDF visuals to identify anonymous
        # background. Do NOT reclassify them as objects in any reported metric.
        from unittest.mock import patch
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
        from object_truth import ObjectTruth
        sdf = Path(manifest['scene'])
        if hashlib.sha256(sdf.read_bytes()).hexdigest() != manifest['world_sha256']:
            raise ValueError('Detailed visual judge requires the exact source world')
        with patch('object_truth.physical_instance_key',side_effect=lambda m,v:f'{m}/{v}'):
            visual_render = ObjectTruth.from_sdf(sdf, physical_surfaces=True)
    for r in records:
        robot, stamp = r['robot'], r['stamp_ns']
        if not r['accepted']:
            samples.append((np.empty(0,np.intp), np.empty((0,2),np.int64)))
            continue
        rel = Path(robot)/f'{stamp}.npz'
        with np.load(rasters/rel, allow_pickle=False) as p:
            if int(p['stamp_ns']) != stamp: raise ValueError('Different frozen capture')
            ix, owners = p['measured_flat_ix'], p['measured_numeric_owner_plus_one']
            if len(ix)!=len(owners) or np.any((owners[:,0]>0)&(owners[:,0]!=owners[:,1])):
                raise ValueError('Unexpected replacement or unmatched sparse sites')
            samples.append((ix, owners))
            sids, eids, offsets, pixels = (p[k] for k in ('edited_sids','edited_owners','edited_offsets','edited_flat_ix'))
            if list(zip(sids.astype(str),eids.tolist())) != [(str(a),int(b)) for a,b in r['edits']]:
                raise ValueError('Edited IDs do not match inference report')
        with np.load(directory/'evaluation'/rel,allow_pickle=False) as f:
            labels=f['labels'].reshape(-1)
            world=f['T_world_camera'] if visual_render is not None and len(sids) else None
        if world is not None:
            with np.load(directory/rel,allow_pickle=False) as inp:
                visual_ids=visual_render.label(inp['depth'],inp['K'],world,stride=4).reshape(-1)
        for i, sid in enumerate(sids):
            flat = pixels[offsets[i]:offsets[i+1]]
            target = labels[flat]
            row = dict(robot=robot,stamp_ns=stamp,segment=str(sid),derived_id=int(eids[i]),
                       sites=len(flat),named=int(np.sum(target>0)),background=int(np.sum(target==0)),
                       unknown=int(np.sum(target<0)),disputed=int(np.sum(~np.isin(flat,ix))))
            audit.update({k:row[k] for k in ('sites','named','background','unknown','disputed')})
            edit_rows.append(row)
            if world is not None:
                lab, counts = np.unique(visual_ids[flat[target==0]],return_counts=True)
                visual_names.update({visual_render.instances.get(int(k),'unresolved'):int(v)
                                     for k,v in zip(lab,counts)})
    return dict(**score(directory,manifest,records,samples), edit_audit=dict(
        totals=audit, rows=edit_rows, background_visuals=visual_names if explain_background else None,
        note='Site counts per edit may overlap if source segments dispute a pixel. Background means modeled but outside named instance IDs, not unmatched sensor depth. Visual names are explanatory, never additional scored objects.'))


def audit_edited_rows(clip, manifest, rasters):
    """Classify the *original measured sites* of changed rows after inference.

    Unlike the disjoint local-ID judge, this deliberately includes disputed sites.
    A point appearing on two different rows counts twice; these are row samples,
    not claims of distinct scene coverage.
    """
    samples=Counter(); rows=Counter()
    for robot, frames in manifest['robots'].items():
        for f in frames:
            path=rasters/robot/f"{f['stamp_ns']}.npz"
            if not path.is_file(): continue  # no accepted native projection
            with np.load(path,allow_pickle=False) as a:
                offsets=a['edited_offsets']; ix=a['edited_flat_ix']
                if len(offsets)!=len(a['edited_sids'])+1 or offsets[0]!=0 or offsets[-1]!=len(ix):
                    raise ValueError('Malformed edited-row audit offsets')
            if len(offsets)==1: continue
            with np.load(clip/'evaluation'/f['path'],allow_pickle=False) as g:
                gt=g['labels'].reshape(-1)[ix]
            for lo,hi in zip(offsets[:-1], offsets[1:]):
                row=gt[lo:hi]
                if np.any(row>0): kind='has_named_instance'
                elif len(row) and np.all(row==0): kind='generic_background_only'
                else: kind='unscored_or_mixed_background'
                rows[kind]+=1
                samples.update(named=int((row>0).sum()),background=int((row==0).sum()),unknown=int((row<0).sum()))
    return dict(rows=dict(rows),row_sites=dict(samples))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('manifest',type=Path);p.add_argument('--config',type=Path)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--rasters',type=Path,help='New scratch directory for stride-4 native camera ID rasters')
    p.add_argument('--score-saved',type=Path,help='Rescore the indicated previous report and --rasters; no perception rerun')
    p.add_argument('--explain-background',action='store_true',help='With --score-saved, identify background SDF visuals at edited pixels (judge only)')
    p.add_argument('--max-gap-s',type=float,default=1.);p.add_argument('--step',type=int,default=4)
    args=p.parse_args()
    if args.output.exists() or '.runtime' in args.output.resolve().parts:
        p.error('Choose a new report path outside the recordings.')
    clip=args.manifest.resolve().parent
    manifest=json.loads(args.manifest.read_bytes())
    if set(manifest['robots'])!={'rover_a','rover_b'}: p.error('Expected an isolated paired simulation clip')
    if args.score_saved:
        if not args.rasters: p.error('--score-saved needs --rasters from that exact inference')
        report=json.loads(args.score_saved.read_bytes())
        if report['manifest_sha256'] != hashlib.sha256(args.manifest.read_bytes()).hexdigest():
            p.error('Cannot score rasters against a different clip')
        report.update(rescore_saved(clip,manifest,report['per_frame'],args.rasters,args.explain_background))
        with args.output.open('x') as out:
            json.dump(report,out,indent=2,allow_nan=False);out.write('\n')
        return
    if not args.config: p.error('Inference requires the production coordinator --config')
    if args.rasters:
        if '.runtime' in args.rasters.resolve().parts: p.error('Choose scratch output, not recording storage')
        args.rasters.mkdir(exist_ok=False)
    for name in ('CYCLONEDDS_URI','ROS_DISCOVERY_SERVER','ROS_STATIC_PEERS','ROS_SUPER_CLIENT'):
        os.environ.pop(name,None)
    with tempfile.TemporaryDirectory(prefix='crossmaps-warp-local-ros-') as scratch:
        os.environ.update(ROS_LOG_DIR=scratch,ROS_LOCALHOST_ONLY='1',ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST',
                          ROS_DOMAIN_ID='97',RMW_IMPLEMENTATION='rmw_cyclonedds_cpp',HF_HUB_OFFLINE='1')
        records, samples, model = predict(clip,manifest,args.config,args.step,args.max_gap_s,args.rasters)
    result=score(clip,manifest,records,samples)
    accepted=sum(r['accepted'] for r in records)
    result.update(schema=1,clip=clip.name,manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                  model=model,step=args.step,max_gap_s=args.max_gap_s,frames=len(records),accepted=accepted,
                  arms=['native','same_native_inference_plus_warp'],
                  scoring='Only current numeric measured surface points. At least 12 visible GT grid pixels per object-frame. Dominant ID needs >=6 measured sites and >=60% of measured sites including unowned. Not full mask IoU or a shared graph solve.',
                  timing='Same native inference used for both arms; MPS barrier. Sequential offline service (all images), NOT live camera age, drops or queue latency; model loading separate.',
                  timing_ms={k:quantiles([r[k] for r in records]) for k in ('native_ms','warp_ms','paired_ms')},
                  edits=sum(len(r.get('edits',[])) for r in records),per_frame=records)
    if args.rasters:
        result['edit_audit']=audit_edited_rows(clip,manifest,args.rasters)
    with args.output.open('x') as out:
        json.dump(result,out,indent=2,allow_nan=False);out.write('\n')
    print(f"{accepted}/{len(records)} integrated; {result['edits']} edits; {args.output}",flush=True)


if __name__=='__main__': main()

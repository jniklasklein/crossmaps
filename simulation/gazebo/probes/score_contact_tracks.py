"""Replay supplemental local RGB-D silhouettes with genuine frozen DINO descriptors.

Experimental diagnostic only. No model, track, matching decision or graph
sees labels or truth poses; scoring uses only retained frames, not intervening
live images. Compare to the untouched source surfaces with identical pose and
certificate settings. The experimental arm preserves recorded local IDs.
"""
from collections import Counter, defaultdict
import argparse, json
from pathlib import Path
import cv2
import numpy as np
from audit_contact_silhouettes import candidates
from replay_part_links import load_inputs
from replay_part_groups import graph
from score_rendezvous_registration import run_match
from score_recorded_shared_ids import summarize
from score_entities import load_cohort, uid, surface_votes, classify
from object_truth import ObjectTruth
from part_cues import load_dense_dino
from collab_mask_tracks import SourceMaskTracks
from collab_part_appearance import capture_dino, retained_support


def measure(run):
    b, frames, _ = load_inputs(run)
    model = load_dense_dino()
    extra, trackers = {}, {}
    for idx, f in enumerate(frames):
        depth, K = f['depth'], f['K']
        bgr = f['rgb']
        grid = depth[::4, ::4]
        proposed = candidates(bgr, depth)[:24]
        masks, descriptors = [], []
        if proposed:
            dense = model.encode(np.ascontiguousarray(bgr[:, :, ::-1]))
        for pixels in proposed:
            y, x = np.unravel_index(pixels, grid.shape)
            z = grid[y,x]
            p = np.column_stack(((x*4-K[0,2])*z/K[0,0], (y*4-K[1,2])*z/K[1,1], z))
            descriptor = capture_dino(dense, p, K)
            if descriptor is None:
                continue
            mask = np.zeros(grid.shape, bool)
            mask[y,x] = True
            masks.append(mask.repeat(4,0).repeat(4,1)[:depth.shape[0],:depth.shape[1]])
            descriptors.append(descriptor)
        key = (f['robot_id'], f['session_id'])
        if key not in trackers:
            trackers[key] = SourceMaskTracks(max_outputs=24)
        rows, _ = trackers[key].observe(stamp_ns=f['stamp_ns'], bgr=bgr, depth=depth, K=K,
            T_local_camera=f['T_local_camera'], masks=masks, dino=descriptors, clip=None,
            quality=[.80]*len(masks), existing_surfaces=f['surfaces'])
        for row in rows:
            row['local_id'] = row['local_id'].replace('maskseg:', 'maskseg:contact:')
            row['entity_id'] = row['entity_id'].replace('mask:', 'mask:contact:')
            row['points_camera'] = retained_support(row['points_camera'])
            row['capture_dino'] = capture_dino(dense, row['points_camera'], K)
        extra[f['id']] = rows
        if idx%20==0:
            print(f'Contact inference {idx+1}/{len(frames)}', flush=True)

    arms = {}
    for label, rows in [('control', frames), ('contact', [dict(f, surfaces=f['surfaces']+extra[f['id']]) for f in frames])]:
        arm, _ = run_match(b, rows, True)
        arms[label] = graph(arm, run.name, label), dict(arm.inferred_memberships)

    truth = json.loads((run/'probe-keyframe-truth.json').read_bytes())['frames']
    scene = ObjectTruth.from_sdf(run/'world/crossmaps_lab.sdf', physical_surfaces=True)
    c = load_cohort(run, physical_surfaces=True, include_point_votes=True)
    control = summarize(c, *arms['control'], True)
    target = defaultdict(lambda: defaultdict(Counter))
    for f in frames:
        fid = f['id']
        labels = scene.label(f['depth'], f['K'], np.asarray(truth[fid]['T_world_camera']), stride=4)
        for s in extra[fid]:
            p = s['points_camera']
            v = surface_votes(p, f['depth'], f['K'], labels, scene.instances, 4)
            name, kind = classify(v,len(p))
            c['point_votes'][fid,s['local_id']] = v,len(p)
            c['rows'].append(dict(robot=f['robot_id'],frame=fid,segment=uid('segment',f['robot_id'],f['session_id'],s['local_id']),
                raw_sid=s['local_id'],session=f['session_id'],raw_eid=s['entity_id'],truth=name,kind=kind))
            if name and name.startswith('tile_atrium/terracotta_'):
                target[name][f['robot_id']][s['entity_id']] += 1
    return dict(run=run.name, captures=len(frames), additional_local_observations=sum(map(len, extra.values())),
                local_terracotta_observations=target, control=control, contact=summarize(c, *arms['contact'], True))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    cv2.setNumThreads(1)
    print(json.dumps(measure(parser.parse_args().run.resolve()), indent=2))

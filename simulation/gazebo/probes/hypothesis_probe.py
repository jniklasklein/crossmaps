#!/usr/bin/env python3
"""Offline shadow selection among verified two-rover loop measurements. No map writes.

No scene, simulator truth, colours, operator decision, or current optimized
alignment enters this policy. Each retained loop must have a camera measurement.
"""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path
import json
import math
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'crossmaps_dino_experimental'))
from collab_geometry import pose_delta, valid_transform

POLICY = dict(independent_baseline_m=.45, translation_base_m=.20, translation_per_m=.18,
              translation_cap_m=1.25, rotation_base_deg=8., rotation_per_m_deg=3.,
              rotation_cap_deg=22., minimum_witnesses=2, max_edges=512)


def select_edges(backend, eligible_ids=None):
    """Return independent IDs of a winner, or abstain; no mutation of backend."""
    def answer(ids, reason, **extra):
        return dict(ids=ids, reason=reason, policy=dict(POLICY), **extra)

    allowed = None if eligible_ids is None else set(eligible_ids)
    inputs = sorted((k,e) for k,e in backend.constraints.items()
                    if e.get('kind') == 'loop' and (allowed is None or k in allowed))
    if len(inputs) > POLICY['max_edges']:
        return answer([], 'edge_budget_exceeded', eligible=len(inputs))
    tracks = defaultdict(list)
    poses, groups = {}, {}
    for key, f in backend.keyframes.items():
        poses[key] = valid_transform(f['T_local_camera'])
        groups[key] = (f['robot_id'], f['source_id'])
        tracks[groups[key]].append((f['stamp_ns'],key))
    travel = {}
    for track in tracks.values():
        path = 0.
        previous = None
        for _,k in sorted(track):
            if previous is not None:
                path += float(np.linalg.norm(poses[k][:3,3] - poses[previous][:3,3]))
            travel[k], previous = path, k
    normalized, sources = [], set()
    for key, edge in inputs:
        a,b = edge['target_frame'], edge['source_frame']  # z maps B camera -> A camera
        if groups[a][0] == groups[b][0]:
            raise ValueError('Expected a cross-rover edge')
        z = valid_transform(edge['T_targetcamera_sourcecamera'])
        if groups[a] > groups[b]:
            a,b,z = b,a,np.linalg.inv(z)
        sources.add((groups[a],groups[b]))
        normalized.append((key,a,b,z))
    n = len(normalized)
    if len(sources) > 1:
        return answer([], 'multiple_session_pairs', eligible=n)
    invposes = {k:np.linalg.inv(p) for k,p in poses.items()}
    compatible = np.eye(n,dtype=bool)
    independent = np.zeros((n,n),dtype=bool)
    for i,j in combinations(range(n),2):
        _,ai,bi,zi = normalized[i]
        _,aj,bj,zj = normalized[j]
        length = (abs(travel[ai]-travel[aj]) + abs(travel[bi]-travel[bj]))/2
        tmax = min(POLICY['translation_cap_m'], POLICY['translation_base_m']+POLICY['translation_per_m']*length)
        rmax = min(POLICY['rotation_cap_deg'], POLICY['rotation_base_deg']+POLICY['rotation_per_m_deg']*length)
        # Transport camera measurements with the intervening raw odometry.
        # Evaluate in both endpoint frames; neither storage order nor which
        # rover issued the original retrieval can break a borderline tie.
        pred_j = invposes[aj] @ poses[ai] @ zi @ invposes[bi] @ poses[bj]
        pred_i = invposes[ai] @ poses[aj] @ zj @ invposes[bj] @ poses[bi]
        tj,rj = pose_delta(pred_j,zj); ti,ri = pose_delta(pred_i,zi)
        compatible[i,j] = compatible[j,i] = max(ti,tj)<=tmax and math.degrees(max(ri,rj))<=rmax
        separation = min(np.linalg.norm(poses[ai][:3,3]-poses[aj][:3,3]), np.linalg.norm(poses[bi][:3,3]-poses[bj][:3,3]))
        independent[i,j] = independent[j,i] = ai!=aj and bi!=bj and separation>=POLICY['independent_baseline_m']
    votes = compatible & independent
    order = sorted(range(n), key=lambda i:(-int(votes[i].sum()),normalized[i][0]))
    # Deterministic greedy clique per seed, not an exact maximum-clique solver.
    best, leaders = 0,set()
    for i in range(n):
        clique = [i]
        for j in order:
            if votes[j,clique].all():
                clique.append(j)
        score = len(clique)
        if score > best:
            best,leaders = score,set()
        if score == best:
            leaders.add(tuple(sorted(clique)))
    info=dict(eligible=n, best_witness_count=best, tied_witness_sets=len(leaders))
    if best < POLICY['minimum_witnesses']:
        return answer([], 'insufficient_independent_evidence', **info)
    members=sorted({i for group in leaders for i in group})
    if not compatible[np.ix_(members,members)].all():
        return answer([], 'tied_incompatible_hypotheses', **info)
    return answer([normalized[i][0] for i in min(leaders)], 'independent_consensus', **info)


def main():
    if __package__:
        from .score_separation import load_json, member, plain_file
    else:
        from score_separation import load_json, member, plain_file
    from io import BytesIO
    import re
    import zipfile
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recording', type=Path)
    args=parser.parse_args()
    evidence=args.recording/'evidence'
    state=load_json(evidence/'state.json',32*1024**2)
    if state.get('schema')!='crossmaps_collaborative_store_v1':
        parser.error('Unrecognized recording')
    frames={}
    for source, session in state['sessions'].items():
        for key in session['keyframe_ids']:
            if not re.fullmatch('[0-9a-f]{20}', key) or key in frames or len(frames)>=4096:
                parser.error('Invalid or oversized retained frame index')
            path=evidence/f'frame-{key}.npz'
            plain_file(path,32*1024**2)
            with zipfile.ZipFile(path) as archive:
                meta=member(archive,'metadata',metadata=True)
                if meta['id']!=key or meta['source_id']!=source or meta['robot_id']!=session['robot_id']:
                    parser.error('Frame identity mismatch')
                info=archive.getinfo('T_local_camera.npy')
                if info.file_size>512:
                    parser.error('Oversized raw pose')
                meta['T_local_camera']=np.load(BytesIO(archive.read(info)),allow_pickle=False)
                frames[key]=meta
    print(json.dumps(select_edges(SimpleNamespace(keyframes=frames,constraints=state['constraints'])),indent=2))


if __name__ == '__main__':
    main()

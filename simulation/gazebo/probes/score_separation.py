#!/usr/bin/env python3
"""Offline scalar descriptor discrimination on one completed twin-room or maze trial.

Read *only* the saved descriptors; no models, ROS, registration, commands,
checkpoint restore or writes. Labels come from achieved holds, not decisions.
"""
import argparse
import io
import json
import math
from pathlib import Path
import re
import stat
import sys
import zipfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_separation import score_separation


def plain_file(path, limit):
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_size > limit:
        raise ValueError(f'Expected a bounded regular file: {path.name}')


def load_json(path, limit):
    plain_file(path, limit)
    return json.loads(path.read_bytes())


def member(archive, name, *, metadata=False):
    info = archive.getinfo(name+'.npy')
    if info.file_size > (1024*1024 if metadata else 64*1024):
        raise ValueError('Oversized saved descriptor/metadata')
    data = io.BytesIO(archive.read(info))
    version = np.lib.format.read_magic(data)
    if version not in ((1,0),(2,0)):
        raise ValueError('Unsupported npy descriptor version')
    read_header = np.lib.format.read_array_header_1_0 if version==(1,0) else np.lib.format.read_array_header_2_0
    shape, _, dtype = read_header(data)
    if metadata:
        if shape != () or dtype.kind != 'U':
            raise ValueError('Invalid frame metadata format')
    elif len(shape)!=1 or shape[0]>4096 or dtype != np.dtype('float32'):
        raise ValueError('Invalid saved descriptor format')
    if math.prod(shape)*dtype.itemsize != info.file_size-data.tell():
        raise ValueError('Descriptor payload length mismatch')
    data.seek(0)
    a = np.load(data, allow_pickle=False)
    if metadata:
        return json.loads(str(a.item()))
    if not np.isfinite(a).all():
        raise ValueError('Nonfinite stored descriptor')
    return a if a.size else None


def descriptors(folder, meta):
    with zipfile.ZipFile(folder/f"frame-{meta['id']}.npz") as archive:
        # Same quality filter, stable ordering, top-32 cap and missing-cue
        # handling as Backend._cache_features; no need to load pixels/depth.
        surfaces = meta['surfaces']
        if not isinstance(surfaces,list) or len(surfaces)>256:
            raise ValueError('Malformed persisted surface list')
        if any(not isinstance(s,dict) or type(s.get('quality')) not in (float,int)
               or not math.isfinite(s['quality']) for s in surfaces):
            raise ValueError('Invalid surface quality')
        inds = sorted((i for i,s in enumerate(surfaces) if s['quality']>=.3),
                      key=lambda i:-surfaces[i]['quality'])[:32]
        features = {}
        for name in ('dino','clip'):
            vectors = [v for i in inds if (v:=member(archive,f's{i}_{name}')) is not None]
            features[name] = np.vstack(vectors) if vectors and all(v.shape==vectors[0].shape for v in vectors) else None
        return dict(geometry_descriptor=member(archive,'geometry_descriptor'),
                    global_descriptor=member(archive,'global_descriptor'), _surface_features=features)


def evaluate(run, limit=256):
    if not 1<=limit<=2048:
        raise ValueError('Pair cap must be 1–2048 per labeled window')
    folder = Path(run)/'evidence'
    report = load_json(folder/'evaluation.json',1024**2)
    b = report['benchmark']
    if (report['schema']!=1 or b['schema']!=1 or b.get('scenario_id') not in ('twin_rooms_v1','rendezvous_maze_v1')
            or report['run_id']!=b['run_id'] or b['status']!='completed'):
        raise ValueError('Expected a completed twin-room or maze benchmark recording')
    if report.get('status')!='ready' or b.get('protocol_clean') is not True or b.get('complete_telemetry') is not True:
        raise ValueError('Requires a clean completed trial with ready ground truth and complete telemetry')
    state = load_json(folder/'state.json',32*1024**2)
    if state.get('schema')!='crossmaps_collaborative_store_v1':
        raise ValueError('Unsupported evidence store')
    metadata=[]
    if set(state['robots'])!={'rover_a','rover_b'} or set(state['robots'].values())!=set(state['sessions']):
        raise ValueError('Expected one retained source session per rover')
    missing_meta = 0
    errors = (OSError, TypeError, KeyError, ValueError, zipfile.BadZipFile)
    seen = set()
    for robot,source in state['robots'].items():
        session=state['sessions'][source]
        if not isinstance(session['keyframe_ids'],list) or len(session['keyframe_ids'])>2048:
            raise ValueError('Oversized frame index')
        for key in session['keyframe_ids']:
            if not isinstance(key,str) or not re.fullmatch('[0-9a-f]{20}',key) or key in seen:
                raise ValueError('Invalid/duplicate retained frame ID')
            seen.add(key)
            try:
                path = folder/f'frame-{key}.npz'
                plain_file(path,32*1024**2)
                with zipfile.ZipFile(path) as archive:
                    meta=member(archive,'metadata',metadata=True)
                if (meta['id']!=key or meta['source_id']!=source or meta['robot_id']!=robot
                        or meta['session_id']!=session['session_id'] or type(meta['stamp_ns']) is not int):
                    raise ValueError('Frame identity mismatch')
            except errors:
                missing_meta+=1
                continue
            metadata.append(meta)
    def load(meta):
        try:
            return descriptors(folder,meta)
        except errors:
            return None
    result=score_separation(metadata,b['windows'],limit=limit,descriptor_loader=load)
    return dict(result,schema=1,run_id=b['run_id'],appearance=b['appearance'],
                recorded_retrieval=b['experiment']['retrieval_mode'],unreadable_frame_metadata=missing_meta)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('recording',type=Path)
    p.add_argument('--max-pairs-per-window', type=int, default=256)
    p.add_argument('--json',action='store_true')
    args=p.parse_args()
    try:
        result=evaluate(args.recording,args.max_pairs_per_window)
    except (OSError,ValueError,KeyError,TypeError) as error:
        p.exit(1,f'Probe unavailable: {error}\n')
    if args.json:
        print(json.dumps(result,indent=2,allow_nan=False))
        return
    print(result['run_id'], result['appearance'], '(recorded retrieval: '+result['recorded_retrieval']+')')
    for arm,s in result['scores'].items():
        print(f"{arm:9} AUC {s['auc'] if s['auc'] is not None else 'unavailable'}; "
              f"alias scores {s['aliases']}; shared-view scores {s['shared_views']}")
    for w in result['windows']:
        print(f"{w['id']}: {w['scored_common']} scored / {w['sampled']} sampled / {w['possible_pairs']} possible; unknown {w['unknown_pairs']}")
    print('Unreadable frame metadata:',result['unreadable_frame_metadata'])
    for warning in result['warnings']:
        print('Warning:',warning)
    print(result['interpretation'])


if __name__=='__main__':
    main()

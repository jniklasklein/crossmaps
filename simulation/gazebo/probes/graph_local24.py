"""E24. Refit sensor-only scale, apply to body travel, rebuild all local evidence.

The two schedules share corrected motion and object tracks, never matching
results. Original centres isolate the motion change. Reselected centres
apply the original distance/time rule to corrected motion.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from full_data import TrackInputs, file_hash, motion, stream, write
from graph_bearing23 import calibrated
from mv_roman_graph import decode, packet
from mv_roman_landmarks import clusters
from paired_prepare import CAMERA_FLU, ORDER, centres
from scene_witness import _load


def corrected(camera, scale):
    """Scale displacement relative to the initial body, not the optical offset."""
    if not .75 <= scale <= 1.25 or not np.isfinite(camera).all():
        raise ValueError('Invalid motion or multiplier')
    body = (camera @ CAMERA_FLU)[:, :3, 3]
    moved = camera.copy()
    moved[:, :3, 3] += (scale-1.) * (body - body[0])
    return moved


def schedules(record, stamps, old, moved):
    original = [row['index'] for row in record['centres']]
    if original != centres(stamps, old @ CAMERA_FLU):
        raise ValueError('Different original schedule')
    return dict(fixed=set(original), natural=set(centres(stamps, moved @ CAMERA_FLU)))


def prepare(original, out, name, arrays):
    cv2.setNumThreads(1)
    source = original/'data'/name
    record = json.loads((source/'index.json').read_bytes())
    manifest, stamps, initial, report = motion(original/'raw', name)
    with np.load(source/'motion.npz', allow_pickle=False) as archive:
        if (record['local'] != 'wheel+IMU' or not np.array_equal(stamps, archive['t_ns']) or
                not np.array_equal(initial, archive['T_local_camera'])):
            raise ValueError('Motion mismatch')
    run = dict(owner=name, xyz=(initial @ CAMERA_FLU)[:, :3, 3], t=np.asarray(stamps))
    scale = calibrated(original, temporal=True)(run, *arrays)['full_symmetric']['scale']
    trajectory = corrected(initial, scale)
    body = trajectory @ CAMERA_FLU
    selected = schedules(record, stamps, initial, trajectory)
    dest = dict(fixed=out/'data'/name, natural=out/'natural'/'data'/name)
    rows = {k: [] for k in dest}
    digest = sha256()
    print(name, scale, {k:len(v) for k,v in selected.items()}, flush=True)
    for folder in dest.values():
        folder.mkdir(parents=True)
    with (dest['fixed']/'motion.npz').open('xb') as f:
        np.savez_compressed(f, t_ns=stamps, T_local_camera=trajectory)
    (dest['natural']/'motion.npz').hardlink_to(dest['fixed']/'motion.npz')

    def survey():
        for i, frame in enumerate(stream(original/'raw', name, manifest, stamps, trajectory)):
            if i and i % 1000 == 0:
                print(name, i, '/', len(stamps), flush=True)
            for column in (np.int64(stamps[i]), frame['rgb'], frame['depth'], frame['K'], trajectory[i]):
                digest.update(column.tobytes())
            file = None
            for key, keep in selected.items():
                if i not in keep:
                    continue
                path = dest[key]/(frame['id']+'.npz')
                if file is None:
                    with path.open('xb') as f:
                        np.savez_compressed(f, rgb=frame['rgb'], depth=frame['depth'])
                    file = path
                else:
                    path.hardlink_to(file)
                rows[key].append(dict(key=frame['id'], index=i, t=int(stamps[i]), K=frame['K'],
                                      body=body[i], camera=trajectory[i], sha256=file_hash(path)))
            yield frame

    tracks = clusters(TrackInputs(survey(), trajectory))
    payload = packet(dict(objects=tracks, anchors={}))
    with (dest['fixed']/'tracks.bin').open('xb') as f:
        f.write(payload)
    (dest['natural']/'tracks.bin').hardlink_to(dest['fixed']/'tracks.bin')
    distance = float(np.linalg.norm(np.diff(body[:, :3, 3], axis=0), axis=1).sum())
    report.update(scale=scale, uncorrected_path_m=report['path_m'], path_m=distance,
                  uncorrected_motion_hash=record['motion_hash'])
    for key, folder in dest.items():
        if len(rows[key]) != len(selected[key]):
            raise ValueError('Missing centre')
        write(folder/'index.json', dict(name=name, samples=len(stamps), sha256=digest.hexdigest(),
              local='wheel+IMU+full_symmetric', stamps=np.array(stamps),
              diagnostic=dict(report, schedule=key),
              motion_hash=file_hash(folder/'motion.npz'), track_hash=sha256(payload).hexdigest(),
              path_m=distance, centres=rows[key]))
    return dict(name=name, samples=len(stamps), scale=scale, tracks=len(tracks),
                fixed=len(rows['fixed']), natural=len(rows['natural']),
                common=len(selected['fixed'] & selected['natural']), path_m=distance)


def rebuild(original, anchors, out, workers=6):
    if not anchors.is_file():
        raise ValueError('Expected sealed scene anchors')
    raw = _load(original, anchors)
    for job in (out, out/'natural'):
        job.mkdir(exist_ok=True, parents=True)
        if not (job/'raw').exists():
            (job/'raw').symlink_to((original/'raw').resolve(), target_is_directory=True)
        if not (job/'raw').samefile(original/'raw'):
            raise ValueError('Wrong source')
    results = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(prepare, original, out, n,
                            tuple(raw[n+'_'+s] for s in ('xyz','desc','index'))) for n in ORDER]
        for task in as_completed(jobs):
            row = task.result()
            results[row['name']] = row
            print('Ready', row, flush=True)
    write(out/'local.json', dict(anchors=file_hash(anchors), runs={n:results[n] for n in ORDER}))


def verify(original, anchors, out):
    """Audit stored schedules, motion and image identity without loading reference poses."""
    from full_dense import _Drive

    raw = _load(original, anchors)
    summary = json.loads((out/'local.json').read_bytes())
    if summary['anchors'] != file_hash(anchors) or set(summary['runs']) != set(ORDER):
        raise ValueError('Different source or incomplete rebuild')
    for n in ORDER:
        old = _Drive(original/'raw', original/'data', n)
        run = dict(owner=n, xyz=(old.poses @ CAMERA_FLU)[:, :3, 3], t=old.stamps)
        arrays = (raw[n+'_'+s] for s in ('xyz', 'desc', 'index'))
        ratio = calibrated(original, temporal=True)(run, *arrays)['full_symmetric']['scale']
        expected = corrected(old.poses, ratio)
        plans = schedules(dict(centres=old.centres), old.stamps, old.poses, expected)
        record = summary['runs'][n]
        if (ratio != record['scale'] or record['samples'] != len(old.stamps) or
                record['common'] != len(plans['fixed'] & plans['natural'])):
            raise ValueError('Change in calibration or clocks')
        original_tracks = (original/'data'/n/'tracks.bin').read_bytes()
        track_hash = None
        for key, job in [('fixed', out), ('natural', out/'natural')]:
            drive = _Drive(job/'raw', job/'data', n)
            path = job/'data'/n
            meta = json.loads((path/'index.json').read_bytes())
            rebuilt = (path/'tracks.bin').read_bytes()
            if (not np.array_equal(old.stamps, drive.stamps) or
                    not np.array_equal(expected, drive.poses) or
                    sorted(plans[key]) != [c['index'] for c in drive.centres] or
                    record[key] != len(drive.centres) or
                    record['tracks'] != len(decode(rebuilt)['objects']) or
                    meta['track_hash'] != sha256(rebuilt).hexdigest() or
                    meta['diagnostic']['schedule'] != key or
                    meta['diagnostic']['scale'] != ratio or
                    (track_hash is not None and meta['track_hash'] != track_hash)):
                raise ValueError('Different poses, tracks or centre selection')
            track_hash = meta['track_hash']
            for i, c in enumerate(drive.centres):
                if c['sha256'] != file_hash(path/(c['key']+'.npz')):
                    raise ValueError('Changed RGB-D bytes')
                if key == 'fixed' and any(c[s] != old.centres[i][s]
                                          for s in ('key', 'K', 't', 'sha256')):
                    raise ValueError('Not a paired centre')
        print(n, record, 'previous tracks', len(decode(original_tracks)['objects']))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('original', 'anchors', 'out'):
        p.add_argument(key, type=Path)
    p.add_argument('--workers', type=int, default=6)
    p.add_argument('--verify', action='store_true')
    args = p.parse_args()
    if args.verify:
        verify(args.original, args.anchors, args.out)
    else:
        rebuild(args.original, args.anchors, args.out, args.workers)

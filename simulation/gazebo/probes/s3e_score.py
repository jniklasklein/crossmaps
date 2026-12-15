"""Post-replay S3E measurements. Reference positions are never mapper inputs.

No orientation is inferred from RTK. Compare lengths of 5 s displacements,
not yaw, relative orientation, contact truth, or global map accuracy.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from s3e_adapter import ROBOTS


def stats(values):
    data = [v for v in values if v is not None]
    if not data:
        return dict(n=0)
    if not np.isfinite(data).all():
        raise ValueError('Non-finite diagnostic')
    return dict(n=len(data), **dict(zip(('p10','median','p90'),
                                     np.percentile(data, [10,50,90]).tolist())))


def reference(path):
    rows = np.loadtxt(path, ndmin=2)
    if (rows.shape[1] != 8 or not np.isfinite(rows).all()
            or np.any(np.diff(rows[:,0]) <= 0)):
        raise ValueError('Expected time-ordered RTK reference')
    return rows


def at(gt, t):
    """Horizontal reference only. Never extrapolate or bridge >1.5 s gaps."""
    i = np.searchsorted(gt[:,0], t)
    if i < len(gt) and gt[i,0] == t:
        return gt[i,1:3]
    if not 0 < i < len(gt):
        return None
    a,b = gt[i-1:i+1]
    if b[0]-a[0] > 1.5:
        return None
    return a[1:3] + (b[1:3]-a[1:3])*((t-a[0])/(b[0]-a[0]))


def chords(rows, gt):
    # Fixed non-overlapping spans; no stitching across independent tracking epochs.
    samples, excluded = [], Counter()
    i = 0
    for j,b in enumerate(rows):
        a = rows[i]
        if b['stamp_ns'] - a['stamp_ns'] < 5_000_000_000:
            continue
        i = j
        x,y = (at(gt, r['stamp_ns']*1e-9) for r in (a,b))
        if a['epoch'] != b['epoch']:
            excluded['reset'] += 1
        elif x is None or y is None:
            excluded['reference'] += 1
        else:
            local = np.linalg.norm(np.subtract(b['position'],a['position'])[:2])
            samples.append((local, np.linalg.norm(y-x)))
    return dict(excluded=dict(excluded), local_m=stats(x for x,_ in samples),
                rtk_m=stats(y for _,y in samples),
                abs_error_m=stats(abs(x-y) for x,y in samples),
                signed_error_m=stats(x-y for x,y in samples),
                chords_m=samples)

def trajectories(rows, gt):
    """Local position proxy, one planar rigid fit (no scale) per uninterrupted track.

    Interpolate VO to actual RTK timestamps, not the other way round. Use
    no extrapolation, no cross-reset interpolation and no fits on tiny tracks.
    """
    times = np.array([r['stamp_ns']*1e-9 for r in rows])
    groups = {}
    for t,x,y,*_ in gt:
        j = int(np.searchsorted(times,t))
        if j == len(times):
            continue
        if times[j] == t:
            p = rows[j]['position'][:2]
        elif j == 0 or rows[j-1]['epoch'] != rows[j]['epoch'] or times[j]-times[j-1] > .2:
            continue
        else:
            w = (t-times[j-1])/(times[j]-times[j-1])
            p = (1-w)*np.array(rows[j-1]['position'][:2]) + w*np.array(rows[j]['position'][:2])
        groups.setdefault(rows[j]['epoch'],[]).append((*p,x,y))
    result = []
    for epoch, tracks in groups.items():
        src,dst = np.split(np.array(tracks),2,axis=1)
        if len(src) < 5 or np.linalg.norm(np.ptp(dst,axis=0)) < 1:
            continue
        src -= src.mean(axis=0)
        dst -= dst.mean(axis=0)
        u,_,v = np.linalg.svd(src.T @ dst)
        rot = u @ np.diag([1,np.linalg.det(u @ v)]) @ v
        errors = np.linalg.norm(src @ rot - dst,axis=1)
        result.append(dict(epoch=epoch,samples=len(src),
                           rmse_m=float(np.sqrt(np.mean(errors**2)))))
    return result


def stream(report, gt):
    rows = report['frames']
    motion = [r['motion'] for r in rows]
    shifts = [abs(r['skew_ns'])*1e-6 for r in rows]
    return dict(pairs=len(rows), sensor_counts=report['input_counts'],
                calibration_sha256=report['calibration_sha256'],
                baseline_m=report['baseline_m'], bf=report['bf'], height_m=report['height_m'],
                level_track=report['level_track'], skew_ms=stats(shifts), max_skew_ms=max(shifts),
                coverage={k:stats(r['depth'][k] for r in rows) for k in rows[0]['depth']},
                abs_y_px=stats(r['rectification']['median_abs_y_px'] for r in rows if 'rectification' in r),
                gyro_intervals=sum(m['gyro_used'] for m in motion),
                resets=dict(Counter(m['reason'] for m in motion if m['status']=='reset')),
                epochs=dict(Counter(r['epoch'] for r in rows)),
                vertical_excursion_m=float(np.ptp([r['position'][2] for r in rows])),
                inliers=stats(m['inliers'] for m in motion if m['status']=='tracked'),
                reference_rows=len(gt), distinct_reference_rotations=len(np.unique(gt[:,4:],axis=0)),
                local_xy=trajectories(rows,gt), travel=chords(rows,gt))


def separation(rows, positions):
    # No visibility or direction labels. Proximity does NOT establish contact.
    distances, baselines = [], []
    missing = 0
    for row in rows:
        a,b = (positions[name] for name in row['pair'])
        if a is None or b is None:
            missing += 1
            continue
        d = float(np.linalg.norm(a-b))
        distances.append(d)
        if row['ok']:
            translation = np.asarray(row['T_target_source'])[:3,3]
            baselines.append(dict(pair=row['pair'], horizontal_antenna_distance_m=d,
                                  fitted_camera_distance_m=float(np.linalg.norm(translation))))
    return dict(total=len(rows), missing=missing, distance_m=stats(distances),
                bins_m_0_5_10_20_inf=np.histogram(distances,[0,5,10,20,np.inf])[0].tolist(),
                fits=baselines)


def nearby(inputs, rows, positions):
    """Proximity in the earlier archive, scored only after decisions, not overlap recall."""
    picked = {tuple(r['pair']) for r in rows}
    archive = {}
    distances = []
    for q, meta in sorted(inputs.items(), key=lambda p:(p[1]['stamp_ns'],p[1]['robot_id'])):
        robot = meta['robot_id']
        if positions[q] is None:
            continue
        for peer, ids in archive.items():
            if peer == robot:
                continue
            available = {t:np.linalg.norm(positions[t]-positions[q]) for t in ids}
            retrieved = [d for t,d in available.items() if (q,t) in picked]
            distances.append((min(available.values()),min(retrieved,default=np.inf)))
        archive.setdefault(robot,[]).append(q)
    return dict(scored_query_peers=len(distances),
                bins={str(c):dict(available=sum(int(d<c) for d,_ in distances),
                                  retrieved=sum(int(d<c) for _,d in distances)) for c in (5,10,20)})


def group_motion(rows, positions):
    """Post-hoc movement strata, never used for pair selection or thresholds."""
    counts = {name:dict(checks=0, verified=0) for name in ('under_25cm','at_least_25cm','unknown')}
    for row in rows:
        a,b = (positions[name] for name in row['pair'])
        label = 'unknown' if a is None or b is None else (
            'under_25cm' if np.linalg.norm(a-b)<.25 else 'at_least_25cm')
        counts[label]['checks'] += 1
        counts[label]['verified'] += int(row['ok'])
    return counts


def summarize(folder, replay, reference_dir):
    sensors, positions = {}, {}
    observations = []
    for agent, robot in ROBOTS.items():
        raw = json.loads((folder/(agent+'.json')).read_text())
        gt = reference(reference_dir/(agent.lower()+'_gt.txt'))
        if raw['robot_id'] != robot:
            raise ValueError('Agent mismatch')
        sensors[agent] = stream(raw,gt)
        for row in raw['frames']:
            key = row.get('capture')
            if not key:
                continue
            if (replay['inputs'][key]['stamp_ns'] != row['stamp_ns'] or
                    replay['inputs'][key]['robot_id'] != robot):
                raise ValueError('Capture mismatch')
            positions[key] = at(gt,row['stamp_ns']*1e-9)
            with np.load(folder/'features'/(key+'.npz'),allow_pickle=False) as data:
                m = json.loads(data['metadata'].item())
                if m['input_sha256'] != replay['inputs'][key]['input_sha256']:
                    raise ValueError('Stale features')
                observations.append((m['mask_count'],len(m['surfaces'])))
    if set(positions) != set(replay['inputs']):
        raise ValueError('Mismatched sensor logs')
    local = [r for r in replay['local_pairs'] if r['dt_s'] < 1]
    fits = [r for r in local if r['ok']]
    counts = dict(captures=len(observations), masks=sum(n for n,_ in observations),
                  surfaces=sum(n for _,n in observations), with_surfaces=sum(n>0 for _,n in observations))
    dynamics = dict(checks=len(local), verified=len(fits),
                    fit_rmse_m=stats(row['rmse_m'] for row in fits),
                    discrepancy_m=stats(row['delta_m'] for row in fits),
                    discrepancy_deg=stats(row['delta_deg'] for row in fits))
    cross = separation(replay['all_observations']['pairs'],positions)
    cross['proximity_only'] = nearby(replay['inputs'],replay['all_observations']['pairs'],positions)
    return dict(sensors=sensors, mapper=counts, short_interval=dynamics,
                local_motion=group_motion(replay['local_pairs'],positions),
                cross_rover_top_two=cross)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder', type=Path)
    p.add_argument('replay', type=Path)
    p.add_argument('reference_dir', type=Path)
    p.add_argument('out', type=Path)
    args = p.parse_args()
    output = summarize(args.folder, json.loads(args.replay.read_bytes()), args.reference_dir)
    with args.out.open('x') as file:
        json.dump(output, file, indent=2, allow_nan=False)
        file.write('\n')

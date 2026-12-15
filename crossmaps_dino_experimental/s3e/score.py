"""Position benchmark for S3E references with timestamped metric XYZ."""
import argparse
import json
from pathlib import Path

import numpy as np


def associate(stamps, gt, gap):
    if (gt.ndim != 2 or gt.shape[0] < 3 or gt.shape[1] < 4 or
            not np.isfinite(gt[:, :4]).all() or np.any(np.diff(gt[:, 0]) <= 0)):
        raise ValueError('Expected a dense time-ordered reference with seconds and metric XYZ')
    t = gt[:, 0]
    hi = np.searchsorted(t, stamps).clip(0, len(t)-1)
    lo = (hi-1).clip(0)
    valid = (t[hi] == stamps) | ((stamps >= t[lo]) & (stamps <= t[hi]) & (t[hi]-t[lo] <= gap))
    if not valid.any():
        raise ValueError('No valid reference association; check epochs and interpolation gap')
    return valid, np.column_stack([np.interp(stamps, t, axis) for axis in gt[:, 1:4].T])


def fit(source, target):
    if len(source) < 3 or min(np.linalg.matrix_rank(p-p.mean(0), tol=1e-5) for p in (source, target)) < 2:
        raise ValueError('Rigid alignment needs three non-collinear supported positions')
    u, _, vt = np.linalg.svd((source-source.mean(0)).T @ (target-target.mean(0)))
    sign = np.linalg.det(u @ vt)
    rot = u @ np.diag([1, 1, sign]) @ vt
    return rot, target.mean(0)-source.mean(0) @ rot


def error_stats(a, b):
    errors = np.linalg.norm(a-b, axis=1)
    return dict(count=len(errors), rmse_m=float(np.sqrt(np.mean(errors**2))),
                p95_m=float(np.percentile(errors, 95))) if len(errors) else dict(count=0)


def score(run, references, anchor, gap):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    if anchor is None:
        joins = json.loads((run/'connections.json').read_text())
        if not joins:
            raise ValueError('Run has no connected reference robot')
        anchor = joins[0]['robot_id']
    frames = json.loads((run/'trajectories.json').read_text())
    tracks, metrics = {}, {}
    fig, ax = plt.subplots()
    for robot in sorted({f['robot_id'] for f in frames}):
        rows = [f for f in frames if f['robot_id'] == robot]
        if len({f['session_id'] for f in rows}) != 1:
            raise ValueError('Score one session per robot per sequence')
        cfg = references[robot]
        lever = np.asarray(cfg['tracked_point_in_rectified_camera_m'], dtype=float)
        if lever.shape != (3,) or not np.isfinite(lever).all():
            raise ValueError('Provide the calibrated 3-vector from camera to reference sensor')
        metrics[robot] = dict(retained=len(rows), reference_supported=0, connected_supported=0,
                              local_ate={}, shared_ate={})
        try:
            gt = np.loadtxt(cfg['path'], ndmin=2)
            valid, truth = associate(np.array([r['stamp_ns']/1e9 for r in rows]), gt, gap)
        except (ValueError, OSError) as exc:
            metrics[robot]['reference_error'] = str(exc)
            continue
        def points(field):
            result = np.full((len(rows), 3), np.nan)
            for i, row in enumerate(rows):
                if row[field] is not None:
                    pose = np.asarray(row[field])
                    result[i] = pose[:3, :3] @ lever + pose[:3, 3]
            return result
        local, world = points('T_local_camera'), points('T_world_camera')
        connected = valid & np.isfinite(world).all(1)
        metrics[robot].update(reference_supported=int(valid.sum()), connected_supported=int(connected.sum()))
        try:
            rot, shift = fit(local[valid], truth[valid])
            metrics[robot]['local_ate'] = error_stats(local[valid] @ rot+shift, truth[valid])
        except ValueError as exc:
            metrics[robot]['local_error'] = str(exc)
        tracks[robot] = world[connected], truth[connected]
        ax.plot(*gt[:, 1:3].T, '--', label=f'{robot} reference')
    try:
        if anchor not in tracks:
            raise ValueError('Reference rover has no ground-truth support')
        rot, shift = fit(*tracks[anchor])
    except ValueError as exc:
        for report in metrics.values():
            report['shared_error'] = str(exc)
    else:
        for robot, (world, gt) in tracks.items():
            aligned = world @ rot+shift
            metrics[robot]['shared_ate'] = error_stats(aligned, gt)
            if len(aligned):
                ax.plot(*aligned[:, :2].T, label=f'{robot} CrossMaps')
    ax.set(xlabel='Reference X (m)', ylabel='Reference Y (m)', aspect='equal')
    ax.legend()
    fig.savefig(run/'trajectories.png', bbox_inches='tight')
    plt.close(fig)
    (run/'metrics.json').write_text(json.dumps(dict(anchor=anchor, max_gap_s=gap, robots=metrics), indent=2))
    return metrics


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('references', type=Path)
    parser.add_argument('--anchor', help='Defaults to the reference robot recorded in connections.json')
    parser.add_argument('--max-gap-s', type=float, default=1.5)
    args = parser.parse_args()
    refs = json.loads(args.references.read_text())
    for item in refs.values():
        item['path'] = args.references.parent / item['path']
    print(json.dumps(score(args.run, refs, args.anchor, args.max_gap_s), indent=2))

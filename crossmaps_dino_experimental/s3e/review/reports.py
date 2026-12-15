"""Full-bag odometry scoring and read-only views of archived evaluator evidence."""
import math
import hashlib
import json
from collections import Counter
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np
from s3e.score import associate, fit, error_stats


def read(path):
    return json.loads(path.read_text())


def digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def sampled(points):
    step = max(1, (len(points) + 399) // 400)
    indices = sorted(set(range(0, len(points), step)) | {len(points)-1})
    return points[indices, :2].round(4).tolist()


@lru_cache(maxsize=18)
def reference_map(inputs, origin_s):
    """Keep all rovers in the published XY frame and break paths at GNSS outages."""
    tracks = {}
    for robot, name in [('rover_a','alpha'), ('rover_b','bob'), ('rover_c','carol')]:
        path = inputs / (name+'_gt.txt')
        if not path.exists():
            path = path.with_suffix('.txt.gz')
        try:
            rows = np.loadtxt(path, usecols=(0,1,2), ndmin=2)
        except (ValueError, OSError):
            continue
        if len(rows)<3 or not np.isfinite(rows).all() or np.any(np.diff(rows[:,0])<=0):
            continue
        segments = np.split(rows, np.flatnonzero(np.diff(rows[:,0])>1.5)+1)
        stride = max(1, math.ceil(len(rows)/2000)) if origin_s is None else 1
        tracks[robot] = [part[np.unique(np.r_[np.arange(0,len(part),stride),len(part)-1])] for part in segments]
    if not tracks:
        return {}
    first = min((segments[0][0] for segments in tracks.values()),key=lambda row:row[0])
    origin = np.array([first[0] if origin_s is None else origin_s, first[1], first[2]])
    return {robot:[((part-origin)*[1000,1,1]).round(3).tolist() for part in segments]
            for robot,segments in tracks.items()}


@lru_cache(maxsize=3)
def odometry(rec):
    refs = read(rec.path/'input/references.json')
    result = {}
    for robot, rows in rec.by_robot.items():
        ref = refs[robot]
        poses = np.asarray([r['T_local_camera'] for r in rows])
        xyz = poses[:, :3, 3] + poses[:, :3, :3] @ np.asarray(ref['tracked_point_in_rectified_camera_m'])
        out = dict(total=len(rows), matched=0, xy=sampled(xyz), truth=[], rmse=None)
        try:
            gt = np.loadtxt(rec.path/'input'/ref['path'], ndmin=2)
            mask, truth = associate(np.array([r['stamp_ns']/1e9 for r in rows]), gt, 1.5)
            out['matched'] = int(mask.sum())
            rot, shift = fit(xyz[mask], truth[mask])
            aligned = xyz[mask] @ rot + shift
            out.update(xy=sampled(aligned), truth=sampled(truth[mask]),
                       rmse=error_stats(aligned, truth[mask])['rmse_m'])
        except (ValueError, OSError) as exc:
            out['reason'] = str(exc)
        result[robot] = out
    return result


@lru_cache(maxsize=256)
def archived(folder):
    prov = read(folder/'provenance.json')
    selected = prov['selected']
    summary = read(folder/'summary.json')
    config = read(folder/'config.json')
    return dict(id=hashlib.sha256(str(folder).encode()).hexdigest()[:20],
                recording=selected[0]['session_id'], fingerprint=prov['manifest_sha256'],
                selection=digest(selected), config=digest(config['backend']),
                revision=prov.get('code_revision'), mode=summary['mode'],
                full=prov.get('evaluation_scope')=='full_bag', partial=bool(summary.get('capacity_reason')),
                count=len(selected), date=datetime.fromtimestamp((folder/'provenance.json').stat().st_mtime, timezone.utc).isoformat(timespec='seconds'))


def history(entry, output):
    name = entry['meta']['path'].split('/')[-1]
    folders = [p.parent for p in output.glob('*/run/provenance.json')]
    folders.extend(entry['folder']/mode for mode in ('geometry','semantic'))
    runs = {}
    for f in folders:
        if (f/'provenance.json').is_file() and (f/'summary.json').is_file():
            info = archived(f)
            if info['recording']==name:
                runs[info['id']] = f
    return runs


@lru_cache(maxsize=32)
def evidence(folder):
    summary = read(folder/'summary.json')
    frames = {r['key']:r for r in read(folder/'trajectories.json')}
    snap = read(folder/'snapshot.json')
    accepted = {e['id'] for e in snap['constraints'] if e['active'] and e['kind']=='loop'}
    stages = Counter(dict.fromkeys(('Proposals','Checked','Visual matches','Paired depth','Verified','Active loops'),0))
    groups = {}
    for line in (folder/'candidates.jsonl').read_text().splitlines():
        c = json.loads(line)
        v = c.get('verification',{})
        stages['Proposals'] += 1
        stages['Checked'] += bool(v)
        stages['Visual matches'] += bool(v.get('visual_matches',0))
        stages['Paired depth'] += bool(v.get('depth_correspondences',0))
        stages['Verified'] += bool(v.get('ok'))
        active = c['id'] in accepted
        stages['Active loops'] += active
        reason = 'active_loop' if active else 'verified_without_active_loop' if v.get('ok') else c['reason']
        group = groups.setdefault(reason,dict(count=0, pair=[]))
        group['count'] += 1
        if not group['pair'] and all(c[k] in frames for k in ('source','target')):
            group.update(pair=[dict(robot=frames[c[k]]['robot_id'],stamp=str(frames[c[k]]['stamp_ns'])) for k in ('source','target')],
                         visual=v.get('visual_matches'),depth=v.get('depth_correspondences'),candidate=c['id'])
    robots = {}
    metrics = read(folder/'metrics.json') if (folder/'metrics.json').exists() else {}
    for robot, n in summary['processed'].items():
        retained = [r for r in frames.values() if r['robot_id']==robot]
        connected = sum(r['T_world_camera'] is not None for r in retained)
        m = metrics.get('robots',{}).get(robot,{})
        robots[robot] = dict(input=n,retained=len(retained),connected=connected,matched=m.get('connected_supported'),ate=m.get('shared_ate',{}).get('rmse_m'))
    return dict(stages=stages,groups=groups,robots=robots,anchor=metrics.get('anchor'),
                runtime=summary['elapsed_s'],capacity=summary.get('capacity_reason'),
                artifacts=(['odometry.json'] if (folder.parent/'odometry.json').exists() else [])+[n for n in ('metrics.json','provenance.json','config.json','summary.json','trajectories.json','snapshot.json','candidates.jsonl','trajectories.png') if (folder/n).exists()])

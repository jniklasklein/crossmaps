"""Audit the local field of evidence before interpreting a negative graph test."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from terminal_eval import read_grid, sha, CACHE
from collab_scene_context import _nodes
import terminal_data


def profile(frames, extent):
    """The footprint test is on camera centers, not on their visible surfaces."""
    rows = []
    for f in frames:
        xy = f['T_local_camera'][:2,3]
        rows.append(dict(robot=f['robot_id'],camera_in_grid=bool(np.all(
            (-extent/2 <= xy) & (xy < extent/2))),
            parts=len(f['surfaces']),nodes=len(list(_nodes(f)))))
    return rows

def summary(rows):
    return dict(captures=len(rows),inside=sum(r['camera_in_grid'] for r in rows),
                with_parts=sum(r['parts']>0 for r in rows),
                with_nodes=sum(r['nodes']>0 for r in rows),
                with_three_nodes=sum(r['nodes']>=3 for r in rows),
                nodes=sum(r['nodes'] for r in rows))


def compare(base,wide):
    inputs = []
    results = []
    for folder,side in [(base,20.),(wide,320.)]:
        frames = terminal_data.load(folder)
        grid = read_grid(folder,frames)
        report = json.loads((folder/'score.json').read_bytes())
        if (report['order']!=[f['id'] for f in frames] or report['receipt']['grid']!=sha(folder/CACHE)
                or report['receipt']['truth']!=sha(folder/'truth.json')):
            raise ValueError('Different evidence in corresponding score')
        rows = profile(frames,side)
        schedule = [(r['requester'],r['peer'],r['jobs']) for r in report['lanes']]
        poses = np.stack([r['T_local_camera'] for r in frames])
        features = np.stack([r['global_descriptor'] for r in frames])
        inputs.append((report,schedule,poses,features))
        diag = report['diagnostics']
        reasons = Counter()
        for row in diag:
            veto = row['veto']
            if row['correct']:
                reasons['correct_with_three_tested'] += int(veto['tested']>=3)
                continue
            if not veto['union']:
                reasons['surviving_wrong_different_site'] += int(row['different_site'])
                reasons['surviving_wrong_under_three_tested'] += int(veto['tested']<3)
                reasons['surviving_wrong_zero_depth_tiles'] += int(max(veto['tiles'])==0)
            reasons['rejected_by_both'] += int(veto['scene'] and veto['depth'])
        results.append(dict(side_m=side,total=summary(rows),later=summary(rows[16:]),
                            diagnostics=reasons,per_frame=rows))
        del frames, grid
    (r0,q0,p0,x0),(r1,q1,p1,x1) = inputs
    for key in ('code','grid','truth'):
        if r0['receipt'][key]!=r1['receipt'][key]:
            raise ValueError('Changed '+key)
    if r0['order']!=r1['order'] or not np.array_equal(p0,p1):
        raise ValueError('Different observations or poses')
    return dict(runs=results,identical_jobs=q0==q1,identical_descriptors=np.array_equal(x0,x1),
                max_descriptor_abs_change=float(np.max(np.abs(x0-x1))),
                identical_geometry=True,score_sha256=[sha(p/'score.json') for p in (base,wide)])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base','wide','out'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    result = compare(args.base,args.wide)
    with args.out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)
        stream.write('\n')

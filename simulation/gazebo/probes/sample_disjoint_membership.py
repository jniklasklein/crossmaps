"""Prespecified disjoint exposures for the local-membership transfer check.

On the original full 3-Hz source take the first paired exposure at or within
0.4s after offsets 5s and 10s in each 30s bin. No backfill. Reject overlap
with the historical full-maze tuning tape in stamps and packet hashes. Omit
the entire pair if either camera repeats decoded RGB + depth from the tuning
tape or from an earlier retained pair, regardless of timestamp/odometry.
World truth is linked for the grader; this sampler never loads label values.
This tests new footage, not a new layout, trajectory or robot.
"""
import argparse
from bisect import bisect_left
import hashlib
import os
from pathlib import Path

import numpy as np
from export_retained_maze import digest, read, write
from sample_maze_bursts import paired


def choose_disjoint(ticks, origin):
    keep=[]
    for start in range(origin,ticks[-1]+1,30_000_000_000):
        for offset in (5_000_000_000,10_000_000_000):
            target=start+offset;i=bisect_left(ticks,target)
            if i<len(ticks) and ticks[i]-target <= 400_000_000:keep.append(ticks[i])
    return keep


def rgbd_digest(path):
    h=hashlib.sha256()
    with np.load(path,allow_pickle=False) as d:
        for field in ('bgr','depth'):
            a=d[field]
            h.update(a.dtype.str.encode('ascii')+b'\0')
            h.update(np.asarray(a.shape,dtype='<u8').tobytes());h.update(a.tobytes())
    return h.hexdigest()


def sample(source, historical, out):
    source=source.resolve(strict=True); historical=historical.resolve(strict=True);out=out.resolve()
    if out.exists() or any(p in out.parents for p in (source,historical)) or '.runtime' in out.parts:
        raise ValueError('Use an empty, un-managed sibling path')
    m=read(source/'manifest.json');old=read(historical/'manifest.json')
    if old['source_manifest_sha256']!=digest(source/'manifest.json'):raise ValueError('Historical selection used a different source')
    kept=set(choose_disjoint(paired(m),m['origin_ns']))
    oldrows=[(r,f) for r,rows in old['robots'].items() for f in rows]
    if not kept or kept & {f['stamp_ns'] for _,f in oldrows}:raise ValueError('No fresh disjoint selection')
    old_hashes=set(); seen=set()
    for _,row in oldrows:
        h=digest(historical/row['path'])
        if h!=row['sensor_sha256']:raise ValueError('Tuning capture no longer matches frozen manifest')
        old_hashes.add(h);seen.add(rgbd_digest(historical/row['path']))
    rows={r:[] for r in m['robots']}
    bystamp={r:{f['stamp_ns']:f for f in items} for r,items in m['robots'].items()}
    skipped=0
    for t in sorted(kept):
        pair={};rgbd=set()
        for r,items in bystamp.items():
            row=items[t]
            p=row['path'];h=digest(source/p)
            if h in old_hashes:raise ValueError('Found reused sensor payload')
            if not (source/'evaluation'/p).is_file():raise ValueError('Missing scorer payload')
            vis=rgbd_digest(source/p);rgbd.add(vis)
            pair[r]=dict(row,sensor_sha256=h,rgbd_sha256=vis)
        if len(rgbd)!=len(rows) or seen & rgbd:
            skipped+=1;continue
        seen.update(rgbd)
        for r,row in pair.items():rows[r].append(row)
    if not all(rows.values()):raise ValueError('No fresh RGB-D content')
    out.mkdir();(out/'evaluation').mkdir()
    for r,items in rows.items():
        for prefix in (Path(),Path('evaluation')):
            (out/prefix/r).mkdir()
            for f in items:os.link(source/prefix/f['path'],out/prefix/f['path'])
    os.link(source/'evaluation/route.json',out/'evaluation/route.json')
    write(out/'manifest.json',dict(m,robots=rows,mode='disjoint_local_membership_full_route',
        origin_ns=min(row['stamp_ns'] for items in rows.values() for row in items),source_origin_ns=m['origin_ns'],source_manifest_sha256=digest(source/'manifest.json'),
        excluded_manifest_sha256=digest(historical/'manifest.json'),sampling_policy=__doc__,
        excluded_stamps_and_hashes=len(oldrows),candidate_pairs=len(kept),pairs_rejected_as_duplicate_rgbd=skipped))


def seal_selection(clip,path):
    """Portable identity of the transfer fixture without its image payloads."""
    m=read(clip/'manifest.json')
    if m['mode']!='disjoint_local_membership_full_route' or 'pairs_rejected_as_duplicate_rgbd' not in m:
        raise ValueError('Not a strictly content-disjoint subset')
    sums=set()
    for r,rows in m['robots'].items():
        for f in rows:
            p=clip/f['path'];s=rgbd_digest(p)
            if digest(p)!=f['sensor_sha256'] or s!=f['rgbd_sha256'] or s in sums:
                raise ValueError('Duplicated or changed retained sensor content')
            sums.add(s)
    write(path,dict(manifest_sha256=digest(clip/'manifest.json'),
        source_manifest_sha256=m['source_manifest_sha256'],excluded_manifest_sha256=m['excluded_manifest_sha256'],
        sampling_policy=m['sampling_policy'],candidate_pairs=m['candidate_pairs'],
        rejected_pairs=m['pairs_rejected_as_duplicate_rgbd'],excluded_tuning_captures=m['excluded_stamps_and_hashes'],
        retained_by_rover=m['robots']))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('source','historical','out'):p.add_argument(arg,type=Path)
    p.add_argument('--receipt',type=Path,help='Optional external immutable selection proof')
    a=p.parse_args();sample(a.source,a.historical,a.out)
    if a.receipt:seal_selection(a.out,a.receipt)

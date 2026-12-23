"""Systematic full-drive paired-camera bursts. The selection sees timestamps only.

Predeclared policy: from the first source exposure, retain the first three
available paired exposures in [0, 1.15s) of each 15s simulation-time bin.
Never pad a gap, borrow from another bin, or use labels, place, detections,
hold timing or image content to choose a view. Intended for offline baselines
that need native adjacent frames but cannot afford every 3 Hz exposure.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from export_retained_maze import ROBOTS, digest, gaps, read, write

BIN = 15_000_000_000
WINDOW = 1_150_000_000
LIMIT = 3


def paired(m):
    rows = m['robots']
    if set(rows) != set(ROBOTS):
        raise ValueError('Need both simulator cameras')
    ticks = []
    for r in ROBOTS:
        stamps = [row['stamp_ns'] for row in rows[r]]
        if (not stamps or any(type(t) != int or t <= 0 for t in stamps)
                or any(a >= b for a,b in zip(stamps,stamps[1:]))
                or any(row['path'] != f'{r}/{t}.npz' for row,t in zip(rows[r],stamps))):
            raise ValueError(f'Invalid, duplicate or reordered {r} capture')
        ticks.append(stamps)
    if ticks[0] != ticks[1] or ticks[0][0] != m['origin_ns']:
        raise ValueError('Need exact paired exposure stamps from the camera origin')
    return ticks[0]


def choose(ticks, origin, end):
    """Bin endpoints are integer simulation stamps; report empty/partial bins."""
    if not ticks or origin != ticks[0] or end < ticks[-1] or end-origin > 3600*10**9:
        raise ValueError('Invalid whole-drive camera bounds')
    bins = [dict(index=i, start_ns=origin+i*BIN, raw_pairs=0, in_window=0, selected_ns=[],
                 window_truncated_by_end=(end < origin+i*BIN+WINDOW))
            for i in range((end-origin)//BIN+1)]
    for stamp in ticks:
        i, delta = divmod(stamp-origin,BIN)
        b = bins[i]
        b['raw_pairs'] += 1
        if delta < WINDOW:
            b['in_window'] += 1
            if len(b['selected_ns']) < LIMIT:
                b['selected_ns'].append(stamp)
    return bins


def verify_route(src, m):
    if (m.get('mode') != 'isolated_gazebo_whole_maze' or m.get('schema') != 1
            or m['evaluation'].get('route') != 'evaluation/route.json'):
        raise ValueError('Expected the complete full-camera simulator recording')
    route_path=src/'evaluation'/'route.json'
    receipt=read(route_path)
    scene=Path(m['scene'])
    if digest(scene) != m['world_sha256']:
        raise ValueError('Original scene receipt changed')
    plan=read(scene.parent/'scene.json')['benchmark']
    if (receipt.get('status') != 'completed' or receipt.get('run_id') != src.name
            or receipt.get('scenario_id') != plan['id'] or plan['id'] != 'rendezvous_maze_v1'
            or not plan['phases'] or plan['route_sha256'] != m['route_sha256']
            or plan['route_sha256'] != hashlib.sha256(json.dumps(plan['phases'],sort_keys=True,
                                                separators=(',',':')).encode()).hexdigest()):
        raise ValueError('Unbound run/plan or incomplete route')
    windows=receipt['windows']
    if ([(p['id'],p['kind']) for p in plan['phases']] != [(w['id'],w['kind']) for w in windows]
            or any(w.get('completed') is not True or type(w['start_ns']) != int
                   or type(w['end_ns']) != int or not 0 <= w['start_ns'] <= w['end_ns'] for w in windows)
            or any(a['end_ns'] > b['start_ns'] for a,b in zip(windows,windows[1:]))):
        raise ValueError('Missing, unfinished, disordered or overlapping hold window')
    return windows,plan['route_variant'],digest(route_path)


def phase_counts(windows, ticks, kept):
    # Route windows describe holds, not all the time spent reaching those holds.
    def period(t):
        for w in windows:
            if t < w['start_ns']:
                return (w['id'],'drive_to')
            if t <= w['end_ns']:
                return (w['id'],'dwell')
        return ('after_finish','parked')
    raw,selected=defaultdict(list),defaultdict(list)
    for t in ticks: raw[period(t)].append(t)
    for t in kept: selected[period(t)].append(t)
    spans=[]
    prev=ticks[0]
    for w in windows:
        spans.extend([(w['id'],'drive_to',prev,w['start_ns']), (w['id'],'dwell',w['start_ns'],w['end_ns'])])
        prev=w['end_ns']
    spans.append(('after_finish','parked',prev,max(ticks[-1],prev)))
    rows=[]
    for name,kind,start,end in spans:
        src,sub=raw[name,kind],selected[name,kind]
        rows.append(dict(phase_id=name, period=kind, start_ns=start,end_ns=end,source_pairs=len(src),selected_pairs=len(sub),
                         source_first_ns=src[0] if src else None, source_last_ns=src[-1] if src else None,
                         selected_first_ns=sub[0] if sub else None, selected_last_ns=sub[-1] if sub else None))
    return rows


def make(src,out):
    src,out = Path(src).resolve(),Path(out).resolve()
    m=read(src/'manifest.json')
    ticks=paired(m)
    windows, variant, route_sha=verify_route(src,m)
    bins=choose(ticks, m['origin_ns'], max(ticks[-1],windows[-1]['end_ns']))
    kept=[t for b in bins for t in b['selected_ns']]
    chosen=set(kept)
    hz=read(Path(m['scene']).parent/'scene.json').get('camera_hz')
    if hz is not None and (not isinstance(hz,(int,float)) or not 0 < hz <= 120):
        raise ValueError('Invalid nominal camera rate in scene')
    intervals=np.diff(ticks)
    source_rate=dict(nominal_camera_hz=hz,
                     largest_observed_pair_gap_s=float(max(intervals,default=0)/1e9),
                     approx_missing_ticks_between_pairs=(int(np.maximum(np.rint(intervals*hz/1e9)-1,0).sum())
                                                       if hz else None),
                     note='Cadence estimate only; the recorder stores complete paired packets. Unobserved frames cannot be attributed to an individual camera.')
    stats=dict(source_pairs=len(ticks), selected_pairs=len(kept), bins=len(bins),
               empty_bins=sum(not b['selected_ns'] for b in bins),
               partial_nonempty_bins=sum(0 < len(b['selected_ns']) < LIMIT for b in bins),
               pairs_outside_window=sum(b['raw_pairs']-b['in_window'] for b in bins),
               pairs_beyond_cap=sum(b['in_window']-len(b['selected_ns']) for b in bins),
               interval_scope='actual paired timestamps; an exposure absent from both recordings is not identifiable')
    if not kept or out == src or src in out.parents:
        raise ValueError('Need a new non-nested output')
    out.mkdir(exist_ok=False)
    dest=out/'evaluation'
    dest.mkdir()
    grabs={r:[] for r in ROBOTS}
    oracle={}
    sensor_keys={'stamp_ns','bgr','depth','K','T_local_camera'}
    for r in ROBOTS:
        (out/r).mkdir()
        (dest/r).mkdir()
        for row in m['robots'][r]:
            t, rel=row['stamp_ns'],row['path']
            with np.load(src/rel,allow_pickle=False) as d:
                if int(d['stamp_ns']) != t or set(d.files) != sensor_keys:
                    raise ValueError('Not the expected clean synchronized RGB-D input')
            if t not in chosen:
                continue
            gt=src/'evaluation'/rel
            with np.load(gt,allow_pickle=False) as d:
                if set(d.files) != {'labels','T_world_camera'}:
                    raise ValueError('Incomplete evaluator artifact')
            os.link(src/rel,out/rel)
            os.link(gt,dest/rel)
            grabs[r].append(dict(stamp_ns=t,path=rel,sensor_sha256=digest(out/rel)))
            oracle[rel]=digest(dest/rel)
    # The independent label archive is never linked into the estimator input tree.
    os.link(src/'evaluation'/'route.json',dest/'route.json')
    phases=phase_counts(windows,ticks,kept)
    report=dict(policy='first three paired exposures in [0,1.15s) of each 15s camera-origin bin',
                stats=stats, bins=bins, phases=phases, source_pair_gaps=gaps(m['robots'][ROBOTS[0]]),
                source_camera_cadence=source_rate,
                source_manifest_sha256=digest(src/'manifest.json'), source_route_receipt_sha256=route_sha)
    write(dest/'sampling.json',report)
    write(dest/'rasters.json',oracle)
    # Match the full-route scorecard contract; stats describe the selected footage,
    # not extra hidden captures available to either arm.
    out_manifest=dict(m, mode='isolated_gazebo_whole_maze_systematic_bursts', robots=grabs,
                      source_manifest_sha256=report['source_manifest_sha256'], source_run_id=src.name,
                      route_run_id=src.name, route_profile=variant, route_status='completed',
                      route_windows=[{k:w[k] for k in ('id','kind','start_ns','end_ns','completed')} for w in windows],
                      source_gaps={r:gaps(v) for r,v in grabs.items()},
                      sampling_policy=report['policy'], sampling_stats=stats,
                      route_plan_sha256=m['route_sha256'], route_sha256=route_sha,
                      evaluation=dict(m['evaluation'], sampling='evaluation/sampling.json',
                                      rasters_sha256=digest(dest/'rasters.json'), sampling_sha256=digest(dest/'sampling.json')))
    write(out/'manifest.json',out_manifest)
    print(f'{out}/manifest.json: {stats}',flush=True)
    return out_manifest


def audit_opportunities(src, out):
    """Evaluator only: which bilateral GT instances did sampling lose?

    An opportunity means the instance is visible in at least one actual exposure
    on *each* source, not necessarily at the same time. It is not a prediction.
    The estimator inputs are already frozen; this audit never changes selection.
    """
    from score_entities import POLICY
    src,out=Path(src),Path(out)
    m,sub=read(src/'manifest.json'),read(out/'manifest.json')
    if sub['source_manifest_sha256'] != digest(src/'manifest.json') or m['evaluation']['stride'] != POLICY['stride']:
        raise ValueError('Different source recording or visibility policy')
    ticks,kept=paired(m),set(paired(sub))
    if not kept.issubset(ticks):
        raise ValueError('Selection is not a subset of the camera source')
    names={int(k):v for k,v in m['evaluation']['instances'].items()}
    populations={label:{r:Counter() for r in ROBOTS} for label in ('all','bursts')}
    simultaneous={label:Counter() for label in populations}
    for t in ticks:
        views={}
        for r in ROBOTS:
            with np.load(src/'evaluation'/r/f'{t}.npz',allow_pickle=False) as d:
                labels=d['labels']
                ids,cts=np.unique(labels[labels>0],return_counts=True)
                views[r]={names[int(i)] for i,c in zip(ids,cts) if c>=POLICY['min_visible_fraction']*labels.size}
            populations['all'][r].update(views[r])
            if t in kept: populations['bursts'][r].update(views[r])
        overlaps=views[ROBOTS[0]] & views[ROBOTS[1]]
        simultaneous['all'].update(overlaps)
        if t in kept: simultaneous['bursts'].update(overlaps)
    result={}
    for scope,counts in populations.items():
        joint=sorted(set(counts[ROBOTS[0]]) & set(counts[ROBOTS[1]]))
        structure=lambda x: x.startswith('architecture/')
        result[scope]=dict(observed_on_either=len(set.union(*(set(v) for v in counts.values()))),
                           observed_by_source={r:len(c) for r,c in counts.items()}, jointly_visible=len(joint),
                           structures=sum(map(structure,joint)), nonstructural_objects=sum(not structure(n) for n in joint),
                           simultaneously_visible=len(simultaneous[scope]), jointly_visible_names=joint,
                           visible_views_by_instance={n:{r:counts[r][n] for r in ROBOTS} for n in joint})
    result.update(schema=1,min_visible_fraction=POLICY['min_visible_fraction'],label_stride=POLICY['stride'],
                  source_manifest_sha256=digest(src/'manifest.json'), subset_manifest_sha256=digest(out/'manifest.json'),
                  note='Opportunity counts only, independent of detections, local ownership and shared-ID predictions.',
                  bilateral_opportunities_omitted=sorted(set(result['all']['jointly_visible_names'])
                                                        -set(result['bursts']['jointly_visible_names'])))
    write(out/'evaluation'/'opportunities.json',result)
    return result


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('source',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--audit-only',action='store_true',help='After freezing the subset, compare full vs selected GT opportunity counts')
    a=p.parse_args()
    if a.audit_only:
        summary=audit_opportunities(a.source,a.out)
        print({k:summary[k]['jointly_visible'] for k in ('all','bursts')})
    else:
        make(a.source,a.out)

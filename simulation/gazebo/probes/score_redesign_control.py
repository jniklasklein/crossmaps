"""Summarise two independent cold controls; score only after inference has ended.

Each route requires file-for-file sensor frames, native replay_preassignment_dense
record output, and a complete preassign_shared.py result at STOCK/shared.json.
No inference or simulator processes are started, and no existing report is
overwritten. Optional fixture ZIPs are hashed so another evaluator can replay
identical inputs instead of relying on regeneration producing identical pixels.
"""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile

import numpy as np

from score_preassignment_dense import local, owner_checksum
from warp_proposal_supply import run as score_mask_supply


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_archive(archive, clip, names):
    """Hash archived payloads, not just the ZIP: don't misidentify an old clip."""
    expected={'manifest.json',*names,*('evaluation/'+name for name in names)}
    with zipfile.ZipFile(archive) as z:
        files=[x.filename for x in z.infolist() if not x.is_dir()]
        if len(files)!=len(expected) or set(files)!=expected:
            raise ValueError('Different fixture archive contents')
        for name in expected:
            with z.open(name) as stream:
                if hashlib.file_digest(stream,'sha256').hexdigest()!=sha(clip/name):
                    raise ValueError('Archive/clip mismatch: '+name)
    return dict(name=archive.name,bytes=archive.stat().st_size,sha256=sha(archive))


def distribution(values):
    a = np.asarray(values, dtype=float)
    if not a.size or np.any(~np.isfinite(a)) or np.any(a < 0):
        raise ValueError('Missing or invalid elapsed time')
    return dict(n=len(a), mean=float(a.mean()), p50=float(np.median(a)),
                p95=float(np.percentile(a, 95)))


def score(clip, stock, archive=None):
    m = json.loads((clip/'manifest.json').read_bytes())
    rec = json.loads((stock/'record.json').read_bytes())
    shared = json.loads((stock/'shared.json').read_bytes())
    mhash = sha(clip/'manifest.json')
    rows = sorted((row['stamp_ns'], r, row['path']) for r, group in m['robots'].items() for row in group)
    if rec['mode'] != 'record' or rec['device'] != 'mps' or shared['retention_policy'] != 'unmodified':
        raise ValueError('Expected genuine all-frame MPS inference and native retention')
    if (mhash != rec['manifest_sha256'] or mhash != shared['clip_manifest_sha256']
            or rec['config_sha256'] != shared['config_sha256']
            or rec['input_sha256'] != [sha(clip/name) for _,_,name in rows]
            or [(t,r) for t,r,_ in rows] != [(x['stamp_ns'],x['robot']) for x in rec['frames']]
            or len(rows) != shared['captures']):
        raise ValueError('Mismatched or missing captured inputs')
    stats = local(clip, stock/'control')
    supply = score_mask_supply(clip,stock/'control'/'proposals',False)
    ss = shared['strict_on_retained']
    frames = [x['control'] for x in rec['frames']]
    timing = [x['timings'] for x in frames]
    return dict(profile=m['route_profile'], starts=m['starts'], world_sha256=m['world_sha256'],
                manifest_sha256=mhash, config_sha256=rec['config_sha256'],
                ordered_sensor_digest=hashlib.sha256(''.join(rec['input_sha256']).encode('ascii')).hexdigest(),
                archive=None if archive is None else verify_archive(archive,clip,[name for _,_,name in rows]),
                captures=len(rows), retained=shared['retained_by_robot'],
                shared_evidence_bytes_estimate=shared['encoded_evidence_bytes_estimate'],
                confirmed_cross_constraints=shared['confirmed_cross_constraints'], relative_pose=shared['estimated_cross_geometry'],
                scored_shared={k:v['final_state'] for k,v in sorted(ss['objects'].items())},
                jointly_visible_distinct=ss['jointly_visible'], final_group_grades=shared['final_roster_grade']['counts'],
                shared_groups_with_repeated_multi_pot_evidence=shared['final_roster_grade']['groups_witnessed_on_multiple_pots_at_least_twice'],
                local_classes=stats['by_class'], local_pots={k:v for k,v in stats['focus'].items() if 'terracotta_' in k},
                pot_pair_purity=stats['lifetime_pure_pot_pairs'], camera_mixing=stats['neighbor'],
                available_separate_pot_mask_pairs=supply['neighbor_pairs'],
                owner_raster_digest=owner_checksum(stock/'control',m),
                mapped_sensor_inputs=sum(bool(x['accepted']) for x in frames),
                startup_ms=rec['init_ms'], synchronized_local_service_ms=distribution([x['ms'] for x in frames]),
                native_stage_ms={k:distribution([t[k] for t in timing]) for k in sorted(set.intersection(*(set(t) for t in timing)))},
                backend_ingest_ms=shared['backend_ingest_ms'])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--route',nargs=3,action='append',required=True,metavar=('CLIP','STOCK','ZIP_OR_DASH'))
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    routes={};seen=set()
    for clip,stock,z in a.route:
        result=score(Path(clip),Path(stock),None if z=='-' else Path(z))
        if result['ordered_sensor_digest'] in seen or result['profile'] in routes:
            p.error('Repeated sensor cohort or route')
        seen.add(result['ordered_sensor_digest']);routes[result['profile']]=result
    data=dict(schema=1,units='milliseconds; relative translation metres and rotation degrees',
              routes=routes, timing_scope='All captures including the first; synchronized full native local processing, excludes startup, capture, saving, scoring and backend. Stage timers are native wall-clock instrumentation, not separately GPU-synchronized. Not live throughput.',
              scope='Different two-rover trajectories in one static maze atrium; not independent worlds. Truth used only in evaluation. CPU load may differ during sequential measurements.')
    with a.output.open('x') as out:
        json.dump(data,out,indent=2,sort_keys=True,allow_nan=False)
        out.write('\n')


if __name__=='__main__': main()

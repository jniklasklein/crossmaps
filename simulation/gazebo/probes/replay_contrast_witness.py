"""Cold paired experiment: run the optional source-local witness on identical
stock RGB-D, masks, dense DINO tokens and estimated poses; then run the
unchanged production shared backend. Simulator labels are opened only by the
post-prediction judges. Writes new scratch only. No detector inference.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_contrast_witness import ContrastWitnesses,lift_pixels
from collab_membership import evidence_and_current_owners
from collab_shared_projection import SharedProjection,add_scoped_footprints
from preassign_shared import clip_order,load_capture,save_capture


def generate(clip,stock,out,joint_history=True,measure_paint=False,measured_recall=False,allow_recalled_votes=False):
    if allow_recalled_votes and not measured_recall:raise ValueError('Recall must be enabled for this negative control')
    manifest=json.loads((clip/'manifest.json').read_bytes())
    frozen=json.loads((stock/'record.json').read_bytes())
    if hashlib.sha256((clip/'manifest.json').read_bytes()).hexdigest()!=frozen['manifest_sha256']:
        raise ValueError('Stock does not match clip')
    if '.runtime' in out.resolve().parts:raise ValueError('Use fresh scratch, not a recording')
    out.mkdir(exist_ok=False)
    tracks={};counts=Counter();ms=[];paint_ms=[]
    for fid,(t,r,p) in enumerate(clip_order(manifest)):
        if hashlib.sha256((clip/p).read_bytes()).hexdigest()!=frozen['input_sha256'][fid]:
            raise ValueError('sensor bytes changed')
        with np.load(clip/p,allow_pickle=False) as sensor:
            frame=load_capture(stock/'control/shared_inputs',r,t,sensor)
        key=r,frame['session_id']
        if key not in tracks:tracks[key]=ContrastWitnesses(joint_history=joint_history,measured_recall=measured_recall)
        track=tracks[key]
        if not frame['integration_allowed']:
            track.reset_continuity();save_capture(out/'shared_inputs',frame);continue
        with np.load(stock/'control/proposals'/p,allow_pickle=False) as bank:
            if int(bank['stamp_ns'])!=t:raise ValueError('wrong proposals')
            step=int(bank['step']);masks=np.unpackbits(bank['bits'],axis=-1,count=int(bank['width'])).astype(bool)
        with np.load(stock/'features'/p,allow_pickle=False) as feat:
            if int(feat['stamp_ns'])!=t:raise ValueError('wrong tokens')
            dense=dict(features=feat['tokens'],meta=json.loads(str(feat['meta'])))
        with np.load(stock/'control/rasters'/p,allow_pickle=False) as raster:
            native={k:raster[k] for k in raster.files}
        start=time.perf_counter()
        extra,regions=track.observe(stamp=t,depth=frame['depth'],K=frame['K'],pose=frame['T_local_camera'],
            masks=masks,dense=dense,step=step,calibration=frame['calibration_id'])
        frame['surfaces'],ids=evidence_and_current_owners([*frame['surfaces'],*extra],allow_recognition_votes=allow_recalled_votes)
        regions=[(e,pix) for e,pix in regions if e in ids]
        # Native grid values are exactly the samples of the full-res render
        # at the measured lattice (depth-consistency lifting is identity there).
        raster=SharedProjection(r,key[1],t,t*1e-9,None,native['owners'],tuple(native['local_ids']))
        proj=add_scoped_footprints(raster,regions,raster.owners.shape)
        ms.append((time.perf_counter()-start)*1000)
        if measure_paint:
            # Source archives keep a stride-4 subsample of the base owner raster.
            # Re-expand it for full-size rendering cost only; never use its
            # interpolated ownership in the judge. Current depth is exact.
            h,w=frame['depth'].shape
            full=np.repeat(np.repeat(native['owners'],step,0),step,1)[:h,:w]
            canvas=SharedProjection(r,key[1],t,t*1e-9,None,full,tuple(native['local_ids']))
            paint_start=time.perf_counter()
            lifted=lift_pixels(regions,frame['depth'],step)
            high=add_scoped_footprints(canvas,lifted,(h,w))
            paint_ms.append((time.perf_counter()-paint_start)*1000)
            if not np.array_equal(high.owners[::step,::step],proj.owners) or high.local_ids!=proj.local_ids:
                raise ValueError('Full and measured-grid render disagree')
        counts.update(track.diagnostics);counts['published_rows']+=len(regions)
        native.update(owners=proj.owners,local_ids=np.array(proj.local_ids,dtype=str))
        target=out/'rasters'/p;target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as fd:np.savez_compressed(fd,**native)
        save_capture(out/'shared_inputs',frame)
    stats=lambda times: dict(mean=float(np.mean(times)),p50=float(np.median(times)),p95=float(np.percentile(times,95)))
    return dict(joint_history=joint_history,measured_recall=measured_recall,allow_recalled_votes=allow_recalled_votes,counts=dict(counts),ms=stats(ms),
        extra_full_paint_cpu_ms=stats(paint_ms) if paint_ms else None,captures=len(ms),manifest_sha256=frozen['manifest_sha256'])


def report(clip,stock,out,config,stock_shared=None):
    from preassign_shared import run
    from score_preassignment_dense import local
    result={}
    for name,arm in [('control',stock/'control'),('contrast',out)]:
        shared=(json.loads(stock_shared.read_bytes()) if name=='control' and stock_shared else
                run(clip,arm/'shared_inputs',config))
        if shared['clip_manifest_sha256']!=hashlib.sha256((clip/'manifest.json').read_bytes()).hexdigest():
            raise ValueError('Wrong shared baseline')
        raster=local(clip,arm)
        result[name]=dict(local_by_class=raster['by_class'],local_focus=raster['focus'],
            repeatable_bilateral=raster['lifetime_pure_repeatable_on_both'],
            separate_neighbors=raster['lifetime_pure_pot_pairs'],neighbor=raster['neighbor'],
            shared=shared['strict_on_retained'],judged_groups=shared['final_roster_grade']['counts'],
            witnessed_multiple_pots=shared['final_roster_grade']['groups_witnessed_on_multiple_pots_at_least_twice'],
            retained_capture_ids=shared['retained_capture_ids'],retained_bytes=shared['encoded_evidence_bytes_estimate'],
            linked_members=shared['correct_published_members'],confirmed_loops=shared['confirmed_cross_constraints'],
            pose=shared['estimated_cross_geometry'],feature_spaces=shared['feature_spaces'])
    return result


def verify_separated(clip,original,voting,local_only):
    """Entire array payload equality, not just totals (includes member names)."""
    manifest=json.loads((clip/'manifest.json').read_bytes()); result={}
    for channel,reference in (('shared_inputs',original),('rasters',voting)):
        names=[p for _,_,p in clip_order(manifest) if (local_only/channel/p).exists() or (reference/channel/p).exists()]
        if channel=='shared_inputs' and len(names)!=len(clip_order(manifest)):
            raise ValueError('Missing source input')
        sha=hashlib.sha256()
        for name in names:
            data=(local_only/channel/name).read_bytes()
            if data!=(reference/channel/name).read_bytes():raise ValueError(f'Changed {channel}/{name}')
            sha.update(hashlib.sha256(data).digest())
        result[channel]=dict(identical_npz=len(names),ordered_content_sha256=sha.hexdigest())
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('clip',type=Path);p.add_argument('stock',type=Path)
    p.add_argument('out',type=Path);p.add_argument('--config',type=Path,required=True)
    p.add_argument('--stock-shared',type=Path);p.add_argument('--generate-only',action='store_true')
    p.add_argument('--unary',action='store_true',help='Mechanism control; remove only shared pair-history requirement')
    p.add_argument('--measure-paint',action='store_true',help='Also time real full-size painter using expanded native palette and exact depth (not dashboard latency)')
    p.add_argument('--measured-recall',action='store_true',help='Reobserve a certified source patch, including when its old rival is missing')
    p.add_argument('--allow-recalled-votes',action='store_true',help='Replay-only negative control: treat solo recognition as further cross-rover evidence')
    p.add_argument('--verify-separated-with',nargs=2,type=Path,metavar=('ORIGINAL_CONTRAST','VOTING_ARM'),
                   help='Require identical shared input bytes to first arm and rasters to second')
    a=p.parse_args()
    if not a.out.exists():
        stats=generate(a.clip,a.stock,a.out,not a.unary,a.measure_paint,a.measured_recall,a.allow_recalled_votes)
        (a.out/'generation.json').write_text(json.dumps(stats,indent=2))
    else:
        saved=json.loads((a.out/'generation.json').read_bytes())
        if (saved.get('joint_history',True)!=(not a.unary) or saved.get('measured_recall',False)!=a.measured_recall or
                saved.get('allow_recalled_votes',saved.get('measured_recall',False))!=a.allow_recalled_votes):
            p.error('Existing prediction policy does not match')
    if a.verify_separated_with:
        if not a.measured_recall or a.allow_recalled_votes:p.error('Need separated recognition arm to verify')
        print(json.dumps(verify_separated(a.clip,*a.verify_separated_with,a.out),indent=2))
    if not a.generate_only:
        with (a.out/'comparison.json').open('x') as out:
            json.dump(report(a.clip,a.stock,a.out,a.config,a.stock_shared),out,indent=2,allow_nan=False)

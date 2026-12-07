"""Cold online shadow claims from bounded non-keyframe object measurements.

Scores only the physical samples actually kept, plus an all-observation owner
purity check. Labels are not loaded until prediction has returned.
"""
import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import time

import numpy as np
from preassign_shared import clip_order, load_capture
from collab_backend import Backend,identifier
from collab_config import load_config
from collab_micro_witness import MicroBank,compare


def encoded_bytes(banks):
    arrays={};meta=[]
    for r,bank in sorted(banks.items()):
        for key,views in sorted(bank.views.items()):
            for v in views:
                token=str(len(meta));meta.append([key,v.submap,v.seq,v.stamp])
                for name in ('xyz','feature','mount','local_pose'):arrays[token+name]=getattr(v,name)
    arrays['meta']=np.asarray(json.dumps(meta))
    blob=io.BytesIO();np.savez_compressed(blob,**arrays)
    return len(blob.getvalue())


def predict(clip,inputs,robots,settings,only_retained):
    b=Backend(settings);banks={r:MicroBank() for r in robots};ledger=[];latest={};times=[]
    for stamp,r,rel in clip_order(dict(robots=robots)):
        with np.load(clip/rel,allow_pickle=False) as sensor:f=load_capture(inputs,r,stamp,sensor)
        b.ingest(f)
        sid=identifier('source',r,f['session_id']);session=b.sessions[sid]
        tic=time.perf_counter()
        if session['keyframe_ids'] and f.get('integration_allowed',True):
            anchor=b.keyframes[session['keyframe_ids'][-1]];sm=b.submaps[anchor['submap_id']]
            if (anchor['calibration_id']==f['calibration_id'] and anchor['feature_space_id']==f['feature_space_id']
                and 0<=stamp-anchor['stamp_ns']<=1_250_000_000 and (not only_retained or stamp==anchor['stamp_ns'])):
                banks[r].add(f,sm['id'],np.linalg.solve(sm['T_local_submap'],f['T_local_camera']))
        live=any(v['active'] and v['kind']=='loop' for v in b.constraints.values())
        transforms={k:v['T_world_submap'] for k,v in b.submaps.items() if v['aligned']} if live else {}
        claims=compare(banks['rover_a'],banks['rover_b'],transforms)
        times.append((time.perf_counter()-tic)*1000)
        for k in sorted(latest.keys()|claims.keys()):
            if (k in latest)!=(k in claims):ledger.append(dict(stamp=stamp,source=r,members=k,present=k in claims))
        latest=claims
    return banks,latest,ledger,dict(mean=float(np.mean(times)),p50=float(np.median(times)),p95=float(np.percentile(times,95))),b


def judge(clip,inputs,m,banks,claims):
    from score_entities import surface_votes
    from score_scene_graph import node_names
    from score_owner_conversion import trusted
    names={int(k):v for k,v in m['evaluation']['instances'].items()};stride=m['evaluation']['stride']
    weight={};all_votes={}
    claimed_keys={k for pair in claims for k in pair}
    for r,entries in m['robots'].items():
        target={k:vs for k,vs in banks[r].views.items() if k in claimed_keys}
        for e in entries:
            with np.load(clip/e['path'],allow_pickle=False) as sensor:
                f=load_capture(inputs,r,e['stamp_ns'],sensor)
            with np.load(clip/'evaluation'/e['path'],allow_pickle=False) as ev:labels=ev['labels']
            for k,vs in target.items():
                if f['session_id']!=k[1]:continue
                def vote(xyz):
                    v=surface_votes(xyz,f['depth'],f['K'],labels,names,stride)
                    return node_names({k:(v,len(xyz))}).get(k)
                for v in vs:
                    if v.stamp==e['stamp_ns']:weight.setdefault(k,Counter())[vote(v.xyz)]+=1
                rows=[s['points_camera'] for s in f['surfaces'] if str(s.get('entity_id'))==k[-1]]
                if rows:all_votes.setdefault(k,Counter())[vote(np.concatenate(rows))]+=1
    out=[]
    for (a,b),score in claims.items():
        def name(votes,k):
            c=votes.get(k)
            return trusted(c) if c else None
        x,y=name(weight,a),name(weight,b);aa,bb=name(all_votes,a),name(all_votes,b)
        status=('unknown' if None in (x,y,aa,bb) else 'correct' if x==y==aa==bb else 'conflicting')
        out.append(dict(members=[a[-1],b[-1]],score=score,bank_names=[x,y],all_input_names=[aa,bb],state=status))
    return out


def request_rgbd(clip,robots,banks,claims,backend):
    """Offline on-demand check, not an assumption that all raw views were stored.

    Real cross-camera color/depth check on the finalists only. This does NOT
    discharge full native rival/occupied-owner checks or authorize publication.
    """
    from types import SimpleNamespace
    from collab_object_certificates import _observation, _independent_witness
    from collab_compact_links import _candidate, _match
    rel={(r,e['stamp_ns']):e['path'] for r,rows in robots.items() for e in rows}
    fetched={};archive_on_disk=0
    def observations(k):
        nonlocal archive_on_disk
        out=[]
        for v in banks[k[0]].views[k]:
            sub=backend.submaps[v.submap]
            if not sub['aligned']:continue
            fk=(k[0],v.stamp)
            if fk not in fetched:
                path=clip/rel[fk];archive_on_disk+=path.stat().st_size
                with np.load(path,allow_pickle=False) as d:
                    frame=dict(id=fk,stamp_ns=v.stamp,T_local_camera=v.local_pose,surfaces=[],
                               K=d['K'],rgb=d['bgr'],depth=d['depth'])
                backend._cache_features(frame);fetched[fk]=frame
            row=dict(local_id=k[-1],points_camera=v.xyz,dino=v.feature.astype(np.float32),clip=None)
            o=_observation(fetched[fk],k,[row],sub['T_world_submap']@v.mount)
            if o is not None and o['extent']<=.70:
                o['tone']=np.median(o['cols'],axis=0);out.append(o)
        return out
    result=[]
    for pair in claims:
        left,right=map(observations,pair);ws=[]
        for a in left:
            for b in right:
                if _candidate(a,b):
                    w=_match(a,b)
                    if w:ws.append(w)
        context=SimpleNamespace(keyframes=fetched,_distinct_views=backend._distinct_views)
        proof=_independent_witness(sorted(ws,key=lambda w:-w['score']),context)
        result.append(dict(members=[a[-1] for a in pair],passed_view_pairs=len(ws),independent=bool(proof)))
    return dict(pairs=result,fetched_frames=len(fetched),compressed_sensor_file_bytes=archive_on_disk)


def run(clip,inputs,config,only_retained,stress=False):
    path=clip/'manifest.json';m=json.loads(path.read_bytes());cfg=load_config(config)
    if {r['id']:r['domain'] for r in cfg['robots']}!={'rover_a':80,'rover_b':81}:raise ValueError('Simulator only')
    banks,claims,ledger,ms,b=predict(clip,inputs,m['robots'],cfg['backend'],only_retained)
    result=judge(clip,inputs,m,banks,claims)
    controls={}
    if stress:
        # Terminal sensitivity ONLY. Never feeds ground truth, the estimator
        # or the native pose graph. Wrong poses can make real neighbors align.
        original={k:v['T_world_submap'] for k,v in b.submaps.items() if v['aligned']} if any(
            v['active'] and v['kind']=='loop' for v in b.constraints.values()) else {}
        for label,offset in [('revoked',None),('shift_B_world_x_20cm',.20),('shift_B_world_x_minus20cm',-.20)]:
            shifted={k:t.copy() for k,t in original.items()} if offset is not None else {}
            for k,v in shifted.items():
                if b.submaps[k]['robot_id']=='rover_b':v[0,3]+=offset
            alt=compare(banks['rover_a'],banks['rover_b'],shifted)
            controls[label]=judge(clip,inputs,m,banks,alt) if alt else []
    return dict(schema=1,retained_only=only_retained,scope='post-alignment shadow; not production shared IDs',
        clip_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),native_keyframes=len(b.keyframes),native_bytes=b.store_bytes,
        sidecar_payload_bytes=encoded_bytes(banks),sidecar_array_bytes=sum(bank.nbytes() for bank in banks.values()),
        sidecar_ms=ms,stored_views={r:sum(map(len,bank.views.values())) for r,bank in banks.items()},
        terminal_judgements=result,terminal_pose_controls=controls,
        diagnostic_requested_rgbd=request_rgbd(clip,m['robots'],banks,claims,b) if stress else None,
        correct_distinct=sorted({v['bank_names'][0] for v in result if v['state']=='correct'}),
        state_counts=dict(Counter(v['state'] for v in result)),
        added=sum(x['present'] for x in ledger),withdrawn=sum(not x['present'] for x in ledger),history=ledger)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('clip','shared_inputs','config','output'):p.add_argument(k,type=Path)
    p.add_argument('--retained-only',action='store_true')
    p.add_argument('--pose-stress',action='store_true',help='Terminal evaluation-only revoke or perturb the estimated pose')
    a=p.parse_args()
    if a.output.exists() or '.runtime' in a.output.resolve().parts:p.error('use a new scratch output')
    report=run(a.clip,a.shared_inputs,a.config,a.retained_only,a.pose_stress)
    with a.output.open('x') as out:json.dump(report,out,indent=2,allow_nan=False);out.write('\n')

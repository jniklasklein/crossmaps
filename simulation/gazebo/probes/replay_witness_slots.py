"""Spend the native capture grants on causal object witnesses; cold native backend.

Precomputed native grants serve as a fixed motion/storage schedule, not semantic
targets. At each grant only this and two earlier unpublished captures enter the
selector; the link ledger is stamped at grant time, not the chosen exposure.
This tests slot content, not whether a second graph is affordable in production.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from preassign_shared import clip_order, grade, load_capture
from collab_backend import Backend, identifier
from collab_config import load_config
from collab_shared_ids import effective_shared_roster
from collab_witness_slots import WitnessSlots


class GrantedBackend(Backend):
    def _retention_decision(self, source, obs, last):
        return True, 'granted_witness_slot'


def describe(ms):
    return {k:float(v) for k,v in zip(('mean','p50','p95'),(np.mean(ms),np.median(ms),np.percentile(ms,95)))}


def run(clip, inputs, config, baseline):
    manifest_path=clip/'manifest.json'
    sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    if baseline['clip_manifest_sha256']!=sha(manifest_path) or baseline['config_sha256']!=sha(config):
        raise ValueError('Stock control does not match route and config')
    grants=set(baseline['retained_capture_ids'])
    cfg=load_config(config)['backend'].copy()
    cfg['max_store_bytes']=baseline['encoded_evidence_bytes_estimate']
    if cfg.get('shadow_mode',False) or len(grants)!=baseline['retained']:
        raise ValueError('Need a complete, automatic control')
    manifest=json.loads(manifest_path.read_bytes())
    bank=defaultdict(WitnessSlots); clock=[]; heads=[]; backend=GrantedBackend(cfg)
    old={}; timings=[]; cpu=[]; selector=[]; pricing=[]; choices=[]; attempts=[]
    def fid(f):
        return identifier('keyframe',f['robot_id'],f['session_id'],f['seq'])
    def fixed_payload_bytes(f):
        # Compare actual compressed sensors, descriptors and surface records,
        # using fixed-length placeholder graph IDs in the compression metadata.
        # Native ingest also enforces an exact total including the real IDs.
        v=backend._validated(f)
        v.update(id=fid(f),source_id='0'*20,submap_id='1'*20)
        return len(backend._encode_frame(v))
    for stamp,r,rel in clip_order(manifest):
        with np.load(clip/rel,allow_pickle=False) as sensor:
            f=load_capture(inputs,r,stamp,sensor)
        key=fid(f); grant=key in grants
        def afford(candidate,current):
            tic=time.perf_counter()
            delta=fixed_payload_bytes(candidate)-fixed_payload_bytes(current)
            pricing.append(1000*(time.perf_counter()-tic))
            attempts.append(dict(source=r,current=current['seq'],alternative=candidate['seq'],extra_bytes=delta))
            return delta<=0
        tic=time.perf_counter(); prior_pricing=len(pricing)
        chosen=bank[r].step(f,grant,allow_replacement=afford)
        selector.append((time.perf_counter()-tic)*1000-sum(pricing[prior_pricing:]))
        changed=[]
        tic=time.perf_counter(); tic_cpu=time.process_time()
        if chosen is not None:
            backend.ingest(chosen)
            choices.append(dict(source=r,slot_seq=f['seq'],capture_seq=chosen['seq'],
                                lag_s=(stamp-chosen['stamp_ns'])*1e-9,committed=fid(chosen) in backend.keyframes))
            sessions={robot:backend.sessions[s]['session_id'] for robot,s in backend.robots.items()}
            cur={m['id']:g['id'] for g in effective_shared_roster(backend.scene_inputs(),sessions) for m in g['members']}
            changed=[(k,cur.get(k)) for k in sorted(old.keys()|cur.keys()) if old.get(k)!=cur.get(k)]
            old=cur
        cpu.append(time.process_time()-tic_cpu);timings.append(1000*(time.perf_counter()-tic))
        clock.append((key,changed))
        heads.append(dict(id=key,robot=r,stamp=stamp,session=f['session_id'],rel=rel,seq=f['seq'],
                          surface_count=len(f['surfaces']),feature_space=f.get('feature_space_id')))
    for h in heads:h['kept']=h['id'] in backend.keyframes
    result=grade(clip,manifest,inputs,backend,clock,heads,timings,cpu)
    return dict(schema=1,clip=sha(manifest_path),config=sha(config),native_grants=len(grants),
                policy='bounded_object_slots_v1',choices=choices,attempts=attempts,selector_ms=describe(selector),
                comparator_compression_ms=describe(pricing) if pricing else None,
                comparison_price_calls=len(pricing),**result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('clip','shared_inputs','config','baseline','output'):p.add_argument(k,type=Path)
    a=p.parse_args()
    if a.output.exists() or '.runtime' in a.output.resolve().parts:p.error('use a new scratch output')
    result=run(a.clip,a.shared_inputs,a.config,json.loads(a.baseline.read_bytes()))
    with a.output.open('x') as out:json.dump(result,out,indent=2,allow_nan=False);out.write('\n')

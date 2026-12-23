"""Verify runtime preview on immutable archived measurements without launching Gazebo.

python verify_local_arbitration_runtime.py CLIP NATIVE BANK ARBITRATION_PRED REPORT
NATIVE contains control/proposals; BANK contains raw rasters and native peer
packets. Archived masks and native owners are expanded ONLY to call the real
preview path. This tests measured sites and inter-sample noninterference, not
the cost of real-time frontend inference or recovery of unseen image details.
"""
import argparse
import hashlib
import json
from pathlib import Path
import threading
from types import SimpleNamespace

import numpy as np

from benchmark_object_recovery import sha
from preassign_shared import clip_order,load_capture
from collab_perception import PerceptionFleet
from collab_shared_projection import SharedProjection
import collab_competing_names
import collab_revisable_parts


def canonical(image,palette,names):
    """One local label codebook shared by the compared frames, preserving sign."""
    limit=max(int(image.max(initial=0)),-int(image.min(initial=0))-1)
    if limit>8192:raise ValueError('Unexpected label range')
    if len(palette) and limit>len(palette):raise ValueError('Missing source labels')
    lut=np.zeros(2*limit+2,np.int32);offset=limit+1;lut[offset-1]=-1
    for i in range(1,limit+1):
        k=str(palette[i-1]) if len(palette) else str(i)
        if k not in names:names[k]=len(names)+1
        lut[offset+i]=names[k];lut[offset-i-1]=-names[k]-1
    return lut[image+offset]


def run(clip,native,bank,prediction,out):
    receipt=json.loads((prediction/'receipt.json').read_bytes());m=json.loads((clip/'manifest.json').read_bytes())
    if (sha(Path(collab_competing_names.__file__))!=receipt['predictor_sha256'] or
        sha(Path(collab_revisable_parts.__file__))!=receipt['fragment_predictor_sha256'] or
        sha(clip/'manifest.json')!=receipt['manifest_sha256'] or
        sha(native/'record.json')!=receipt['native_record_sha256']):raise ValueError('Different frozen evidence or kernel')
    def fleet(enabled):
        f=object.__new__(PerceptionFleet);f.config={'perception':{'local_object_recovery':True,'arbitrate_local_parts':enabled},
                                                   'input':{'use_sim_time':True}}
        f._snapshot_lock=threading.Lock();f._recovery_nodes={};f._recovery_errors={};f._recovery_frames={};f._recovery_jpegs={}
        return f
    control,mode=fleet(False),fleet(True);states={};counters=dict(matched=0,local_positive_additions=0,
                                                        arbitration_events=0,unresolved_components=0)
    hashes={k:hashlib.sha256() for k in ('sensors','proposals','shared_inputs','native_rasters','output')}
    for t,robot,p in clip_order(m):
        for label,pth in [('sensors',clip/p),('shared_inputs',bank/'shared_inputs'/p)]:
            hashes[label].update(bytes.fromhex(sha(pth)))
        with np.load(clip/p,allow_pickle=False) as d:f=load_capture(bank/'shared_inputs',robot,t,d)
        sess=f['session_id'];nodes=states.setdefault((robot,sess),(SimpleNamespace(),SimpleNamespace()))
        if not f['integration_allowed']:
            for arm,node in zip((control,mode),nodes):arm._update_recovery(node,robot,sess)
            continue
        params=native/'control/proposals'/p;raw_file=bank/'rasters'/p;res=prediction/'recovery/rasters'/p
        for label,pth in [('proposals',params),('native_rasters',raw_file),('output',res)]:hashes[label].update(bytes.fromhex(sha(pth)))
        with np.load(raw_file,allow_pickle=False) as a,np.load(params,allow_pickle=False) as b:
            raw=a['owners'];names=tuple(a['local_ids']);step=int(b['step'])
            masks=np.unpackbits(b['bits'][:96],count=int(b['width']),axis=-1).astype(bool)
        h,w=f['depth'].shape
        def up(x):return x.repeat(step,0).repeat(step,1)[:h,:w]
        frame=SharedProjection(robot,sess,t,t*1e-9,f['rgb'],up(raw),names);expanded=[up(x) for x in masks]
        frame.owners.setflags(write=False)
        for arm,node in zip((control,mode),nodes):
            arm._update_recovery(node,robot,sess,projection=frame,depth=f['depth'],K=f['K'],T=f['T_local_camera'],
                bgr=f['rgb'],stamp=t,masks=expanded,observation={'calibration_id':f['calibration_id']})
            if arm._recovery_errors:raise ValueError(f'Preview unavailable: {arm._recovery_errors}')
        c=control._recovery_frames[robot];new=mode._recovery_frames[robot];common={}
        cb=canonical(c.owners,c.local_ids,common);updated=canonical(new.owners,new.local_ids,common)
        with np.load(res,allow_pickle=False) as expect:
            expected=canonical(expect['owners'],expect['local_ids'],common)
        if not np.array_equal(expected,updated[::step,::step]):raise ValueError('Different measured IDs: '+p)
        changed=updated!=cb;counts=int(changed.sum());sampled=int(changed[::step,::step].sum())
        if counts!=sampled or (cb[changed]>0).any() or (updated[changed]<=0).any():
            raise ValueError('Edited non-measured, positive or unsupported site: '+p)
        ledger=mode.recovery_nodes(robot,sess)['part_arbitration']
        if ledger['source_key']!=[robot,sess] or ledger['capture_stamp_ns']!=t or 'nodes' in ledger or len(ledger['events'])>64:
            raise ValueError('Invalid provenance scope or unbounded ledger')
        counters['matched']+=1;counters['local_positive_additions']+=counts
        counters['arbitration_events']+=len(ledger['events'])
        counters['unresolved_components']+=sum(r['outcome']=='unresolved_occlusion' for r in ledger['events'])
    different=[k for k,v in hashes.items() if v.hexdigest()!=receipt['input_output'][k]['ordered_content_sha256']]
    if counters['matched']!=receipt['mapped'] or different:
        raise ValueError(f'Different banks {different} or incomplete replay ({counters["matched"]}/{receipt["mapped"]})')
    report=dict(**counters,receipt_sha256=sha(prediction/'receipt.json'),kernel_sha256=receipt['predictor_sha256'],
                fragment_kernel_sha256=receipt['fragment_predictor_sha256'],
                runtime_sha256=sha(Path(collab_competing_names.__file__).with_name('collab_perception.py')),
                projection_sha256=sha(Path(collab_competing_names.__file__).with_name('collab_shared_projection.py')),
                scope='Actual runtime derived view on expanded archived native inputs; all measured labels match offline. '
                      'All off-grid C preview pixels and previously positive IDs unchanged; not an end-to-end live run.')
    with out.open('x') as fd:json.dump(report,fd,indent=2);fd.write('\n')
    print(counters)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('clip','native','bank','prediction','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))

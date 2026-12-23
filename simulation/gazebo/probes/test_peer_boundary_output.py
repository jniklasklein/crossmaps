import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

import peer_boundary_output as output


def fixture(tmp_path):
    p=tmp_path/'prediction';(p/'masks').mkdir(parents=True)
    (p/'targets/rover_a').mkdir(parents=True)
    x=np.zeros((12,22),bool);x[2:9,2:7]=True;y=np.roll(x,9,axis=1)
    blob=x|y;blob[8,:]=True;gap=np.zeros_like(x);gap[3:7,9:11]=True
    targets=['rover_a/10.npz','rover_a/20.npz'];files={}
    for t in targets:
        f=p/'targets'/t
        np.savez_compressed(f,bits=np.packbits([blob],axis=-1),width=blob.shape[1],keys=['local:7'])
        files[t]=output._sha(f)
    h=hashlib.sha256()
    for a in (blob,x,y,gap):h.update(a.astype(np.uint8).tobytes())
    sig=h.hexdigest()
    f=p/'masks'/(sig+'.npz');np.savez_compressed(f,before=[blob],sides=[x,y],bridge=gap)
    row=dict(target=targets[0],peer='rover_b/9.npz',reference='rover_b/9.npz',pair='registered:1',
             target_keys=['local:7'],peer_keys=['foo','bar'],kind='split',state='confirmed',
             evidence_sha256=sig,later=[[targets[1],'confirmed']])
    probe=Path(output.__file__).resolve().parent
    xyz=np.array([[0.,0.,1.]],dtype='<f8'); xyz_hash=hashlib.sha256(xyz.tobytes()).hexdigest()
    (p/'witnesses').mkdir();np.save(p/'witnesses'/(xyz_hash+'.npy'),xyz)
    row['witness_xyz_sha256']=xyz_hash
    rec=dict(targets=targets,target_files=files,mask_files={sig:output._sha(f)},applied=[row],hypotheses=[row],
             basis='ownership',reference='peer',challenge='none',manifest_sha256='0'*64,witness='strict',
             validator_sha256=output._sha(probe/'peer_boundary_geometry.py'),
             runner_sha256=output._sha(probe/'peer_boundary_replay.py'),kernel_sha256=output._sha(probe/'peer_boundary_geometry.py'))
    (p/'prediction.json').write_text(json.dumps(rec))
    return p,rec,blob,x,y


def test_archived_connector_and_later_rule_are_bound(tmp_path):
    p,rec,*_=fixture(tmp_path)
    rec['witness']='measured'
    (p/'prediction.json').write_text(json.dumps(rec))
    with pytest.raises(ValueError,match='verifier'):output.materialize(p,tmp_path/'out')
    rec['witness']='strict';(p/'prediction.json').write_text(json.dumps(rec))
    np.save(next((p/'witnesses').glob('*.npy')),np.ones((2,3)))
    with pytest.raises(ValueError,match='3D witness'):output.materialize(p,tmp_path/'out')


def test_stable_reversible_capture_local_artifact_needs_no_clip_labels_or_ids(tmp_path):
    pred,rec,blob,x,y=fixture(tmp_path);out=tmp_path/'out'
    keys=['rover_a/10.npz','rover_a/20.npz']
    raw_hash=output._sha(pred/'targets'/keys[0]);receipt=output._sha(pred/'prediction.json')
    r=output.materialize(pred,out,receipt)
    assert r['scope']=='capture_local_boundary_interpretations_only' and r['changed_target_count']==1
    assert (out/'changed'/keys[0]).exists() and not (out/'changed'/keys[1]).exists()
    restored=output.read_view(pred,out,keys[0],original=True)
    result=output.read_view(pred,out,keys[0])
    assert set(restored)=={'local:7'} and np.array_equal(restored['local:7'],blob)
    assert np.array_equal(result['local:7'],blob&~(x|y))
    provenance,=r['targets'][keys[0]]['edits'];a,b=provenance['derived_keys']
    assert a!=b and a.startswith('view:') and keys[0] in a
    assert np.array_equal(result[a],x) and np.array_equal(result[b],y)
    assert provenance['supporting_later_captures']==[keys[1]]
    assert np.array_equal(output.read_view(pred,out,keys[1])['local:7'],blob)
    assert output._sha(pred/'targets'/keys[0])==raw_hash and output._sha(pred/'prediction.json')==receipt
    # A second materialization with the exact receipt generates the identical
    # scoped key; it does not allocate or publish a local/shared entity name.
    again=output.materialize(pred,tmp_path/'other',receipt)
    assert again['targets'][keys[0]]['edits']==r['targets'][keys[0]]['edits']


def test_stale_replay_or_corrupt_evidence_fails_before_output(tmp_path):
    p,rec,_,_,_=fixture(tmp_path);out=tmp_path/'out';pin=output._sha(p/'prediction.json')
    rec['runner_sha256']='f'*64;(p/'prediction.json').write_text(json.dumps(rec))
    with pytest.raises(ValueError,match='Unexpected prediction'):output.materialize(p,out,pin)
    with pytest.raises(ValueError,match='Stale prediction'):output.materialize(p,out)
    rec['runner_sha256']=output._sha(Path(output.__file__).parent/'peer_boundary_replay.py');(p/'prediction.json').write_text(json.dumps(rec))
    f=next((p/'masks').glob('*.npz'))
    with f.open('ab') as fd:fd.write(b'corruption')
    with pytest.raises(ValueError,match='Modified'):output.materialize(p,out)
    assert not out.exists()


def test_reader_rejects_modified_output_or_baseline_and_not_selected_contradiction(tmp_path):
    p,rec,_,_,_=fixture(tmp_path);out=tmp_path/'out';key=rec['targets'][0]
    output.materialize(p,out)
    with (out/'changed'/key).open('ab') as fd:fd.write(b'changed')
    with pytest.raises(ValueError,match='Modified'):output.read_view(p,out,key)
    assert output.read_view(p,out,key,original=True)
    with (p/'targets'/key).open('ab') as fd:fd.write(b'changed')
    with pytest.raises(ValueError,match='Modified'):output.read_view(p,out,key,original=True)
    rec['applied'][0]['state']='withdrawn';(p/'prediction.json').write_text(json.dumps(rec))
    with pytest.raises(ValueError,match='not a confirmed'):output.materialize(p,tmp_path/'second')

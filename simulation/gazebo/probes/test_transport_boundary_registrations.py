import hashlib
import json

import numpy as np
import pytest

from preassign_shared import _sensor_digest
from registered_object_support import digest
from transport_boundary_registrations import cells, delta, pose4, progress, run, support, surface, transport, within


def pose(x=0,z=0,a=0):
    p=np.eye(4);p[:3,3]=[x,0,z];r=np.deg2rad(a);c,s=np.cos(r),np.sin(r)
    p[:3,:3]=[[c,0,s],[0,1,0],[-s,0,c]];return p


def test_motion_transport_direction_and_independent_local_frames():
    a0,a1=pose(.2,.3,13),pose(.25,.55,26)
    b0,b1=pose(-.4,.7,-13),pose(-.8,1.1,-28)
    ba=pose(-1,.4,37) # Reference only: B local from A local.
    seed=np.linalg.inv(b0)@ba@a0
    expected=np.linalg.inv(b1)@ba@a1
    assert np.allclose(transport(a0,b0,seed,a1,b1),expected)
    assert np.allclose(transport(b0,a0,np.linalg.inv(seed),b1,a1),np.linalg.inv(expected))
    with pytest.raises(ValueError):pose4(np.eye(4)*2)


def test_continuity_accumulates_travel_and_checks_boundaries():
    rows=[dict(ns=t*10**9,pose=pose(x),session='s',calibration='c',allowed=True)
          for t,x in [(1,0),(2,.4),(3,0),(4,.1),(5,.1),(6,.1)]]
    rows[3]['allowed']=False;rows[5]['calibration']='new'
    hist=progress(rows)
    assert within(hist,10**9,2*10**9)==(.4,0)
    assert within(hist,10**9,3*10**9) is None  # returned to start but travelled .8 m
    assert within(hist,2*10**9,5*10**9) is None and within(hist,5*10**9,6*10**9) is None
    assert within(hist,2*10**9,2*10**9) is None and within(hist,5*10**9,51*10**9) is None


def test_wide_accurate_nonplanar_depth_passes_but_plane_or_sham_does_not():
    y,x=np.indices((64,96)); k=np.array([[80.,0,47.5],[0,80.,31.5],[0,0,1]])
    z=2/(1.+.95*np.abs((x-47.5)/80)+.9*np.abs((y-31.5)/80))
    f=surface(z,k)
    yes=support(f,f,pose())
    assert yes['ok'] and yes['source_tiles']==24 and yes['agreement']==1.
    g=surface(np.full_like(z,1.75),k)
    assert not support(g,g,pose())['ok']  # broad flat agreement is not enough
    assert not support(f,f,pose(.8,.4,30))['ok']
    small=z.copy();small[:]=np.nan;small[20:40,29:50]=z[20:40,29:50]
    assert not support(surface(small,k),f,pose())['ok']
    assert cells(np.array([],int),np.array([],int),64,96)==0


def test_never_returns_direct_edges_or_repeated_optical_content_as_new(tmp_path):
    clip,packs=tmp_path/'clip',tmp_path/'packets';clip.mkdir();packs.mkdir()
    robots={'rover_a':[],'rover_b':[]}; hashes=hashlib.sha256()
    for r in robots:(clip/r).mkdir();(packs/r).mkdir()
    y,x=np.indices((64,96)); k=np.array([[80.,0,47.5],[0,80.,31.5],[0,0,1.]])
    z=2/(1.+.95*np.abs((x-47.5)/80)+.9*np.abs((y-31.5)/80))
    for i in range(1,5):
        for r in robots:
            ns=i*10**9;rel=f'{r}/{ns}.npz';pic=np.full((64,96,3),int(i>=3 and r=='rover_a'),np.uint8)
            np.savez(clip/rel,bgr=pic,depth=z,K=k,T_local_camera=np.eye(4),stamp_ns=ns)
            meta=dict(stamp_ns=ns,robot_id=r,calibration_id='c',session_id=r,integration_allowed=True,
                      sensor_sha256=_sensor_digest(pic,z))
            np.savez(packs/rel,metadata=json.dumps(meta),T_local_camera=np.eye(4),K=k)
            hashes.update(bytes.fromhex(digest(packs/rel)));robots[r].append(dict(stamp_ns=ns,path=rel))
    manifest=clip/'manifest.json';manifest.write_text(json.dumps(dict(robots=robots)))
    cfg=tmp_path/'config.json';cfg.write_text('{}')
    inp=tmp_path/'seeds.json';inp.write_text(json.dumps(dict(manifest_sha256=digest(manifest),config_sha256=digest(cfg),
        native_packet_sha256=hashes.hexdigest(),terminal_direct_pairs=[dict(id='parent',T=np.eye(4).tolist(),
            source=robots['rover_a'][0]['path'],target=robots['rover_b'][0]['path'])])))
    dst=tmp_path/'derived.json';run(clip,packs,inp,cfg,dst)
    m=json.loads(dst.read_bytes());assert 'terminal_direct_pairs' not in m
    row,=m['transported_pairs'];assert row['source']==robots['rover_a'][2]['path']
    assert row['source_new_rgbd'] and not row['target_new_rgbd'] and row['seed_id']=='parent'
    assert m['funnel']['repeated_direct_optical_pair']==1 and m['funnel']['repeated_accepted_optical_pair']==1

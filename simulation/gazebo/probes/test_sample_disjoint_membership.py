import hashlib
import json

import numpy as np
import pytest

from sample_disjoint_membership import choose_disjoint, sample, seal_selection


def test_time_only_no_replacement_across_deadline_or_bin():
    origin=1
    ticks=[origin+t for t in (0,5_400_000_000,10_400_000_001,35_330_000_000,40_000_000_000)]
    assert choose_disjoint(ticks,origin)==[ticks[1],ticks[3],ticks[4]]


def test_disjoint_data_and_oracles_stay_separate(tmp_path):
    source,old=tmp_path/'source',tmp_path/'old'
    source.mkdir();old.mkdir();(source/'evaluation').mkdir()
    (source/'evaluation/route.json').write_text('{}')
    ticks=[10,5_000_000_010,10_000_000_010]
    rows={}; old_rows={}
    for r in ('rover_a','rover_b'):
        (source/r).mkdir();(source/'evaluation'/r).mkdir();(old/r).mkdir();rows[r]=[];old_rows[r]=[]
        for i,t in enumerate(ticks):
            p=f'{r}/{t}.npz'
            np.savez(source/p,bgr=np.array([i+10*(r=='rover_b')]),depth=np.array([1.]),stamp_ns=t)
            content=(source/p).read_bytes();(source/'evaluation'/p).write_bytes(b'judge-do-not-open')
            rows[r].append(dict(stamp_ns=t,path=p))
            if i==0:
                (old/p).write_bytes(content)
                old_rows[r].append(dict(stamp_ns=t,path=p,sensor_sha256=hashlib.sha256(content).hexdigest()))
    mf=source/'manifest.json'
    mf.write_text(json.dumps(dict(origin_ns=ticks[0],robots=rows)))
    ex=old/'manifest.json'
    ex.write_text(json.dumps(dict(source_manifest_sha256=hashlib.sha256(mf.read_bytes()).hexdigest(),robots=old_rows)))
    out=tmp_path/'clean';sample(source,old,out)
    m=json.loads((out/'manifest.json').read_text())
    assert [r['stamp_ns'] for r in m['robots']['rover_b']]==ticks[1:]
    seal_selection(out,tmp_path/'selection.json')
    assert json.loads((tmp_path/'selection.json').read_text())['candidate_pairs']==2
    assert (out/'evaluation'/rows['rover_a'][1]['path']).read_bytes()==b'judge-do-not-open'
    # A novel packet stamp alone does not mean new optical evidence. When
    # one camera is parked, drop BOTH cameras at that time, without backfill.
    np.savez(source/rows['rover_b'][2]['path'],bgr=np.array([10]),depth=np.array([1.]),stamp_ns=ticks[2])
    out2=tmp_path/'content';sample(source,old,out2)
    m=json.loads((out2/'manifest.json').read_text())
    assert m['pairs_rejected_as_duplicate_rgbd']==1 and [r['stamp_ns'] for r in m['robots']['rover_a']]==[ticks[1]]
    # A renamed byte-for-byte capture despite another timestamp is not an
    # independent sample. Fail before publishing a partial fixture.
    (source/rows['rover_a'][1]['path']).write_bytes((source/rows['rover_a'][0]['path']).read_bytes())
    with pytest.raises(ValueError,match='reused sensor'):sample(source,old,tmp_path/'should-not-exist')
    assert not (tmp_path/'should-not-exist').exists()

import json

import numpy as np
import pytest

from benchmark_object_recovery import DEFAULT_PROOF, lifetime_iou, proof_for, unchanged_positives


def test_positive_name_preservation_allows_palette_extension_not_id_swap():
    a=np.array([[1, 2, -1, 0]],np.int32)
    b=np.array([[2, 1, 3, 0]],np.int32)
    assert unchanged_positives(a,(),b,('2','1','new'))
    assert not unchanged_positives(a,(),b,('1','2','new'))
    assert not unchanged_positives(a,(),np.zeros_like(a),())


def test_temporal_iou_penalizes_splits_merges_missing_and_background():
    # Rows = generic structure, object A, object B. Col 0 = unclaimed.
    h=np.array([[0,6,0], [0,12,0], [0,0,12]])
    assert lifetime_iou(h,{1,2}) == {'1':12/18,'2':1.}
    one=np.array([[0,0],[0,12],[0,12]])
    assert sorted(lifetime_iou(one,{1,2}).values()) == [0.,.5]
    split=np.array([[0,0,0],[0,6,6],[12,0,0]])
    assert lifetime_iou(split,{1,2}) == {'1':.5,'2':0.}


def test_registered_reference_cannot_be_substituted_or_sealed_as_a_new_route(tmp_path):
    baseline=json.loads(DEFAULT_PROOF.read_bytes())['full_maze']['receipt']['inputs']
    p=tmp_path/'tampered.json'
    p.write_text(json.dumps({'full_maze':{'receipt':{'inputs':dict(baseline,rasters={})}},
                             'new_name':{'receipt':{'inputs':baseline}}}))
    with pytest.raises(ValueError,match='original reference'):
        proof_for('full_maze',p,tmp_path)
    with pytest.raises(ValueError,match='reused'):
        proof_for('new_name',p,tmp_path)

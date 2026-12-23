from types import SimpleNamespace

import numpy as np
import pytest

from replay_blank_parent_envelopes import attach, competing_parts


def region(mask):
    return SimpleNamespace(pixels=mask, area=int(mask.sum()))


def test_signed_native_ownership_and_candidate_conflicts_are_distinct():
    raw = np.array([[0, -1, -3, 2, -1]], np.int32)
    support = np.array([[0, 7, 7, 7, -1]], np.int32)
    guarded, names = attach(raw, ('a','b'), support)
    assert guarded.tolist() == [[0, 3, -3, 2, -1]]
    assert names == ['a','b','experiment:measured-envelope:7']
    resolve, _ = attach(raw, ('a','b'), support, include_tentative=True)
    assert resolve.tolist() == [[0, 3, 3, 2, -1]]
    assert raw.tolist() == [[0, -1, -3, 2, -1]]
    with pytest.raises(ValueError):
        attach(raw, ('experiment:measured-envelope:7','b'), support)


def test_rival_masks_or_strong_material_step_withhold_a_new_parent():
    whole = np.ones((8,12), bool)
    a = whole.copy(); a[:,5:] = False
    b = whole.copy(); b[:,:7] = False
    lab = np.full((8,12,3), 100, np.uint8)
    assert not competing_parts(region(whole), [region(a)], lab)
    assert competing_parts(region(whole), [region(a),region(b)], lab)
    lab[:,6:,1] += 60
    assert competing_parts(region(whole), [], lab)
    lab[:,:,1] = np.arange(12)*5 + 80
    assert not competing_parts(region(whole), [], lab)

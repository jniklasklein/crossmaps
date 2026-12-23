"""Verify the frozen historical replay ablation."""
import math
import pytest

from collab_parent_confidence import confidence_score


def test_missing_features_do_not_masquerade_as_independent_evidence():
    base = confidence_score(.6, .9, .8)
    assert 0 < base < 1
    assert confidence_score(.6, .9, .8, .7) == pytest.approx(.7 * base)
    assert confidence_score(.6, .9, .8, 1.) == pytest.approx(base)
    assert confidence_score(0., 1., 1., 1.) == 0.
    assert confidence_score(1., 1., 0., 1.) == 0.


def test_nonfinite_or_contradictory_evidence_fails_closed():
    assert confidence_score(.9, .9, .9, -1) == 0.
    assert confidence_score(.9, math.nan, .9) == 0.
    assert confidence_score(.9, .9, .9, math.inf) == 0.
    assert confidence_score(.2, .95, .8) < confidence_score(.8, .95, .8)

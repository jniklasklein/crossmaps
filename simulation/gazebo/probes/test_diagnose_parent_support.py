import numpy as np

from diagnose_parent_support import view_support


def test_diagnostic_separates_fragmentation_from_missing_and_mixed_support():
    gt = np.repeat([1, 2, 3, 4], 20).astype(np.int32).reshape(4, 20)
    owners = np.zeros_like(gt)
    owners[0] = [1]*10+[2]*10     # clean fragments with no dominant ID
    owners[1] = -2                # tentative is not an owning ID
    owners[2] = 4                 # same ID on two physical objects
    owners[3] = 4
    assert dict(view_support(owners, gt)) == {
        1:'enough_pixels_in_separate_clean_parts', 2:'insufficient_claimed_pixels',
        3:'would_need_impure_parts_or_new_measurements',
        4:'would_need_impure_parts_or_new_measurements'}


def test_known_background_counts_against_purity_but_unlabeled_does_not():
    g = np.ones((1, 20), np.int32)
    a = np.ones_like(g)
    g[0, 14:] = -1
    assert view_support(a, g) == [(1, 'already_clean_dominant')]
    g[0, 14:] = 0
    assert view_support(a, g) == [(1, 'would_need_impure_parts_or_new_measurements')]

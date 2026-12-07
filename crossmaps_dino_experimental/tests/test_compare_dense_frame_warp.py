import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'simulation/gazebo/probes'))
from compare_dense_frame_warp import score


class DenseFrameWarpScoreTests(unittest.TestCase):
    def test_judges_only_original_sites_and_not_own_previous_predictions(self):
        names = {'1': 'tile_atrium/terracotta_0', '2': 'tile_atrium/terracotta_1'}
        manifest = {'evaluation': {'instances': names, 'stride': 4}}
        labels = np.repeat([1, 2], 12).reshape(2, 12)
        # Two pots first clearly separate. In frame 2 all native IDs vanish;
        # the treatment correctly recovers one, but assigns both the same ID.
        n1 = np.repeat([10, 20], 12)
        n2 = np.zeros(24, int)
        pred = [np.column_stack((n1, n1)), np.column_stack((n2, np.full(24, 10))),
                np.column_stack((n2, np.full(24, 10)))]
        robot = 'rover_a'
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); gt = root/'evaluation'/robot
            gt.mkdir(parents=True)
            for seq in range(3):
                np.savez(gt/f'{seq}.npz', labels=labels)
            out = score(root, manifest, [dict(robot=robot, stamp_ns=i, accepted=True) for i in range(3)],
                        [(np.arange(24), a) for a in pred])
        self.assertEqual(out['newly_owned_measured_pixels_vs_previous_native_owner'],
                         dict(correct=12, wrong=12, reference_ambiguous_or_missing=24))
        p, q = out['pot_pair_confusion']
        self.assertEqual(p['same_dominant_id'], 0)
        self.assertEqual(q['same_dominant_id'], 2)
        a, b = out['by_role']['all']
        self.assertEqual((a['with_dominant_owner'], b['with_dominant_owner']), (2, 6))
        self.assertEqual((a['measured_pixels'], b['measured_pixels']), (72, 72))
        self.assertEqual((b['identity_switches'], b['consecutive_identified_pairs']), (1, 4))


if __name__ == '__main__': unittest.main()

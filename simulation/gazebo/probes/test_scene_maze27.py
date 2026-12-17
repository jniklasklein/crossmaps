"""Fixture-free invariants for the E27 simulation adapter."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import scene_maze27 as sim


def _frame(i, robot):
    return dict(id=str(i), source_id=robot, robot_id=robot, feature_space_id='test',
                stamp_ns=i+1, arrival_s=float(i), T_local_camera=np.eye(4))


class MazeAdapter(unittest.TestCase):
    def test_all_prespecified_clips_are_disjoint_within_route(self):
        self.assertEqual(len(set(sim.names())), 13)
        for run in sim.TWINS:
            (_, start, stop), (_, moving, end) = sorted(c for c in sim.CLIPS.values() if c[0] == run)
            self.assertLess(start, stop)
            self.assertLess(stop, moving)
            self.assertEqual(end-moving, 25*10**9)

    def test_receipt_rejects_reordered_or_mixed_sessions(self):
        name = next(iter(sim.CLIPS))
        frames = [_frame(0, 'a'), _frame(1, 'b'), _frame(2, 'a')]
        receipt = dict(order=sim._order(frames), name=name)
        self.assertIsNone(sim.reference(name, frames, receipt))
        for stream in (frames[::-1], frames[:2], frames+[frames[0]],
                       frames[:2]+[dict(frames[2], source_id='a2')],
                       frames[:2]+[dict(frames[2], feature_space_id='other')]):
            with self.assertRaises(ValueError):
                sim.reference(name, stream, receipt)

    def test_negative_requires_a_bound_not_a_scene_name(self):
        bounds = dict(a=(np.array([0., 0.]), .4), b=(np.array([4., 0.]), .4))
        pose = np.eye(4)
        self.assertEqual(sim.classify(bounds, 'a', 'b', pose), 'wrong')
        # A pose consistent with the separation is *not* a known correct fit.
        pose[0, 3] = 3.2
        self.assertEqual(sim.classify(bounds, 'a', 'b', pose), 'unknown')
        pose[0, 3] = np.nan
        with self.assertRaises(ValueError):
            sim.classify(bounds, 'a', 'b', pose)

    def test_corrupt_grid_rejected_before_measurements_are_loaded(self):
        with TemporaryDirectory() as work, patch.object(sim, 'load_cutoff') as read_frames:
            name = next(iter(sim.MAZE))
            path = Path(work)/(name+'.jsonl')
            path.write_text(json.dumps(dict(baseline={}, identity={}))+ '\n{}\n')
            with self.assertRaisesRegex(ValueError, 'Different E2'):
                sim.load(name, Path(work))
            read_frames.assert_not_called()


if __name__ == '__main__':
    unittest.main()

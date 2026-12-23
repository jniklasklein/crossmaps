import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired_route_arms import array_equal, inventory
from trace_maze_alignment import camera_separation


class FrozenPairTest(unittest.TestCase):
    def test_alignment_disagreement_scored_at_cameras_not_frame_origins(self):
        source = np.eye(4); source[0, 3] = 2.
        rot = np.diag([-1., -1., 1., 1.])
        a = (np.eye(4), source, source)
        b = (rot, source, source)
        self.assertEqual(camera_separation(a, a), 0.)
        # No translation at the origin; at this actual camera the two
        # alignments make predictions four metres apart.
        self.assertEqual(camera_separation(a, b), 4.)

    def test_equal_means_entire_array_schema_and_values(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b = [Path(tmp)/name for name in ('a.npz', 'b.npz')]
            x = np.array([3, 5], dtype=np.int16)
            np.savez(a, ids=x, note=np.array('original'))
            np.savez_compressed(b, note=np.array('original'), ids=x)
            self.assertTrue(array_equal(a, b))
            for other in (x.astype(np.int32), x.reshape((2, 1)), x[::-1]):
                np.savez(b, ids=other, note=np.array('original'))
                self.assertFalse(array_equal(a, b))
            np.savez(b, ids=x)
            self.assertFalse(array_equal(a, b))

    def test_real_clock_and_pose_rejections_count_even_without_raster(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows, frames = {}, []
            for r in ('rover_a', 'rover_b'):
                rows[r] = []
                for t in (1, 2_500_000_001, 6_000_000_001):
                    allowed = t != 2_500_000_001
                    rel = f'{r}/{t}.npz'
                    rows[r].append(dict(stamp_ns=t, path=rel))
                    frames.append(dict(robot=r, stamp_ns=t, control=dict(accepted=allowed)))
                    for arm in (path/'native/control', path/'contrast'):
                        target = arm/'shared_inputs'/rel
                        target.parent.mkdir(exist_ok=True, parents=True)
                        np.savez(target, T_local_camera=np.eye(4), metadata=json.dumps(dict(stamp_ns=t, robot_id=r,
                            calibration_id='same', integration_allowed=allowed,
                            pose_quality=dict(status='ok' if allowed else 'rejected'))))
                        if allowed:
                            raster = arm/'rasters'/rel
                            raster.parent.mkdir(exist_ok=True, parents=True)
                            np.savez(raster, owners=np.array([5]))
            (path/'manifest.json').write_text(json.dumps(dict(robots=rows)))
            record = dict(frames=sorted(frames, key=lambda x:(x['stamp_ns'], x['robot'])))
            got = inventory(path, path/'native', path/'contrast', record)
            self.assertEqual(got['pose_states'], {'ok':4, 'rejected':2})
            self.assertEqual(got['per_robot']['rover_b']['within_witness_horizon'], 1)
            self.assertEqual(got['per_robot']['rover_b']['consecutive_integrated_within_horizon'], 0)
            self.assertEqual(got['different_backend_inputs'], 0)
            np.savez(path/'contrast/rasters/rover_a/1.npz', owners=np.array([6]))
            self.assertEqual(inventory(path, path/'native', path/'contrast', record)['different_local_rasters'], 1)
            with self.assertRaisesRegex(ValueError, 'complete input'):
                inventory(path, path/'native', path/'contrast', dict(frames=record['frames'][1:]))

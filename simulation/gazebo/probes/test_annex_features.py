import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from annex_features import encode, jobs, observation, scoped


def fixture(directory, rgb, depth, K, T, i=0, robot='rover_a', block=0):
    path = directory / f'view-{i}.npz'
    with path.open('xb') as stream:
        np.savez_compressed(stream, rgb=rgb, depth=depth, K=K, T_local_camera=T,
                            index=i, robot=robot, block=block)
    return path


class AnnexFeaturesTests(unittest.TestCase):
    def test_order_and_color(self):
        with tempfile.TemporaryDirectory() as d:
            raw = (np.array([[[1,2,3]]], np.uint8), np.ones((1,1)), np.eye(3), np.eye(4))
            fixture(Path(d), *raw, i=10)
            file = fixture(Path(d), *raw, i=2)
            self.assertEqual([x[0] for x in jobs(Path(d))], [2,10])
            obs = observation(file,'rover_a','session',1)
            self.assertEqual(obs['rgb'].tolist(), [[[3,2,1]]])

    def test_structural_ids_and_namespaces(self):
        self.assertIsNone(scoped(None,'x'))
        self.assertNotEqual(scoped('10','x'),scoped('10','y'))
        for prefix in ('floor:', 'wall:', 'mask:'):
            self.assertTrue(scoped(prefix+'10','x').startswith(prefix))

    def test_output_without_ground_truth(self):
        surface = dict(local_id='4', entity_id=None, dino=np.ones(384), clip=None,
                       points_camera=np.ones((4,3)), quality=.8, support_points=4)
        result = dict(robot_id='rover_b', map_integrated=True, inference_reused=False,
                      surfaces=[surface], mask_count=1, segment_count=1, entity_count=0,
                      timings_ms={}, global_descriptor=np.ones(384), truth='do not copy',
                      feature_space_id='native')
        arrays = encode(Path(__file__),result,'ns')
        self.assertNotIn('truth',arrays['metadata'])
        self.assertEqual(json.loads(arrays['metadata'])['surfaces'][0]['local_id'],'ns:4')
        self.assertEqual(arrays['s0_clip'].size,0)
        with self.assertRaises(ValueError):
            encode(Path(__file__),dict(result,inference_reused=True),'ns')

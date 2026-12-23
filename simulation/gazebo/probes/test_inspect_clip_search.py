"""Fixture-free recording search: no weights, network, or live map."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from collab_dashboard import QueryUnavailable
from inspect_clip_search import PROFILES, RecordedSearch, index, request_fields, samples
from inspect_landmark_dashboard import Inspector, funnel
from inspect_landmark_views import _View, sim


class ClipSearchTests(TestCase):
    def setUp(self):
        root = TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.search = RecordedSearch()
        self.search.encoder = Mock()
        self.search.encoder.text.return_value = np.eye(1, 512, dtype='f')[0]

    def frame(self, i, robot, v=(1, 0), space=next(iter(PROFILES))):
        path = self.root / f'frame-{i}.npz'
        meta = dict(id=str(i), robot_id=robot, feature_space_id=space,
                    surfaces=[dict(local_id='a'), dict(local_id='b', entity_id='7')])
        np.savez(path, metadata=json.dumps(meta), rgb=np.zeros((24, 32, 3), 'u1'),
                 depth=np.ones((24, 32), 'f'), s0_points_camera=np.array([[8., 10., 1.]]),
                 s0_clip=np.pad(np.array(v, 'f'), (0, 510)),
                 s1_points_camera=np.array([[10., 10., 1.]]), s1_clip=np.array([]))
        digest = sim.sha(path)
        row = dict(meta, K=np.eye(3), T_local_camera=np.eye(4))
        return _View(row, (path, False, digest), (path, digest), i)

    def test_rank_per_robot_part_and_visit_original_evidence(self):
        frames = [self.frame(0, 'A', (1, 2)), self.frame(1, 'B', (3, 4)), self.frame(2, 'A')]
        dashboard = object.__new__(Inspector)
        dashboard.inventory = {'Apart-0': None}
        dashboard.scene = Mock(return_value=Mock(frames=frames))
        dashboard.search = self.search
        import threading
        dashboard.lock = threading.Lock()
        with patch('inspect_clip_search.index', wraps=index) as load:
            result = dashboard.query({'scene': 'Apart-0', 'text': ' bed '})
            hits = result['results']
            self.assertEqual([h['frame'] for h in hits], [2, 1])
            self.assertAlmostEqual(hits[1]['score'], .6)
            self.assertIsNone(hits[0]['owner'])
            self.assertEqual(result['parts'], 3)
            self.assertNotIn('thumbnail', hits[0])
            self.assertNotIn('image', hits[0])
            self.assertEqual(hits[0]['points'], [[8., 10., 1.]])
            scene = dashboard.scene()
            scene.robots, scene.index = ['A', 'B'], [0, 1, 0]
            scene.samples.return_value = (np.array(hits[0]['points']), np.array([[10, 11, 12]]))
            frames[2]['local'][0, 3] = 4.
            cloud, _ = dashboard('/api/inspect/Apart-0/local/2')
            self.assertEqual(cloud['points'], [[12., 10., 1., 0, 10, 11, 12]])
            self.assertEqual(cloud['cameras'][0]['transform'], frames[2]['local'].tolist())
            self.assertFalse(frames[2]['rgb'].any())
            dashboard.query({'scene': 'Apart-0', 'text': 'lamp'})
            load.assert_called_once()
            self.search.search('other', [self.frame(3, 'C')], 'bed')
            self.assertEqual(load.call_count, 2)

    def test_fail_closed_on_mismatched_space_or_files(self):
        with self.assertRaises(QueryUnavailable):
            index([self.frame(0, 'A', space='also-512')])
        frame = self.frame(1, 'A')
        with self.assertRaises(ValueError):
            samples(frame, -1)
        self.frame(1, 'A', (0, 1))
        with self.assertRaisesRegex(ValueError, 'changed'):
            index([frame])

    def test_validate_prompt_and_recording(self):
        for bad in ('', ' ', 'a\n', 'x'*161, 1, None):
            with self.assertRaises(ValueError):
                request_fields({'text': bad, 'scene': 'known'}, ['known'])
        with self.assertRaises(ValueError):
            request_fields({'text': 'bed', 'scene': '../other'}, ['known'])

    def test_funnel_distinguishes_instance_category_and_unknown(self):
        self.assertIsNone(funnel('twin_10174_hold'))
        self.assertIsNone(funnel('room1')['observations'])
        self.assertFalse(funnel('Apart-0')['exact'])
        self.assertEqual(funnel('Apart-0')['observations']['kind'], 'category')
        maze = funnel('20261130-133838-55392')
        self.assertTrue(maze['exact'])
        self.assertEqual(maze['queries'], [33, 29, 28, 28, 28, 22])
        self.assertEqual(maze['observations']['kind'], 'object')

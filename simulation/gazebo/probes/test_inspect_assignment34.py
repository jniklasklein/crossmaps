"""Only compare assignments for identical camera evidence and placement."""
from unittest import TestCase

import collab_assignment34 as model
from collab_scene_pipeline import pack, unpack
from inspect_landmark_dashboard import Inspector
from inspect_landmark_graph import assignment_graph
from test_landmarks30 import IDENTITY, camera


class AssignmentView(TestCase):
    def test_preview_scores_and_comparison_use_the_same_cameras(self):
        raw = camera(labels=[1, 1, None, None])
        peer = unpack(*pack(raw))
        for i, patch in enumerate(peer['surfaces']):
            patch['local_id'] = 'peer:' + str(i)
        q, b = model.query(raw), model.describe(peer)
        view = assignment_graph(raw, peer, q, b, IDENTITY, 'GC')
        previews = view['assignments']
        self.assertEqual(set(previews), set(model.METHODS))
        self.assertEqual(view['pairs'], previews['GC']['pairs'])
        greedy = [[side['part'] for side in p['sides']] for p in previews['N']['pairs']]
        self.assertEqual(len(greedy), 4)
        for method, graph in previews.items():
            direct = model.correspond(q.objects, b.objects, IDENTITY, method)
            self.assertEqual(graph['score'], direct.score)
            if method != 'N':
                self.assertEqual(graph['prior_pairs'], greedy)

    def test_no_geometry_does_not_invent_matches(self):
        raw = camera()
        peer = unpack(*pack(camera(depth=2.)))
        view = assignment_graph(raw, peer, model.query(raw), model.describe(peer), IDENTITY, 'HG')
        for graph in view['assignments'].values():
            self.assertEqual((graph['pairs'], graph['edges'], graph['score']), ([], [], 0.))

    def test_requires_matching_baseline(self):
        with self.assertRaisesRegex(ValueError, 'E33'):
            Inspector(None, None, None, assignment='missing control')

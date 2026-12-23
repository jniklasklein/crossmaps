"""Only attribute a changed assignment to scoring on identical inputs."""
from unittest import TestCase

import numpy as np

import collab_independent33 as model
from collab_scene_pipeline import pack, unpack
from inspect_landmark_dashboard import Inspector
from inspect_landmark_graph import expanded_graph, ranking
from test_landmarks30 import CENTERS, IDENTITY, camera


class IndependentView(TestCase):
    def test_compact_is_not_synonymous_with_previously_selected(self):
        points = np.repeat(CENTERS[:1], 2, axis=0)
        raw = camera(points, [1, 1])
        peer = unpack(*pack(camera(points, [7, 7])))
        for i, patch in enumerate(peer['surfaces']):
            patch['local_id'] = 'peer:' + str(i)
        query, target = model.query(raw), model.describe(peer)
        graph = expanded_graph(raw, peer, query, target, IDENTITY, model)
        self.assertEqual(graph['prior_pairs'], [['0','peer:0']])
        self.assertEqual(len(graph['pairs']), 2)
        self.assertTrue(all(p['legacy'] and p['shared'] for p in graph['pairs']))
        self.assertFalse(graph['edges'])
        self.assertEqual([x['part'] for x in graph['pairs'][1]['sides']], ['1', 'peer:1'])
        self.assertEqual(graph['score'], model.correspond(query.objects,target.objects,IDENTITY).score)

    def test_no_graph_and_no_previous_pair(self):
        raw = camera()
        peer = unpack(*pack(camera(depth=2.)))
        graph = expanded_graph(raw, peer, model.query(raw), model.describe(peer), IDENTITY, model)
        self.assertEqual(graph['pairs'], [])
        self.assertEqual(graph['prior_pairs'], [])

    def test_show_only_a_reproducible_ranking(self):
        raw = camera()
        query = model.query(raw)
        choices = [('elsewhere', .95, model.describe(unpack(*pack(camera(color=(10,200,10)))))),
                   ('here', .94, model.describe(unpack(*pack(raw))))]
        shown = ranking(query, choices, IDENTITY, 'here', True, model)
        self.assertEqual(shown['control'], 'elsewhere')
        self.assertEqual(shown['scores'][0]['id'], 'here')
        with self.assertRaisesRegex(ValueError, 'saved choice'):
            ranking(query, choices, IDENTITY, 'elsewhere', True, model)

    def test_unknown_parent_experiment_fails_closed(self):
        with self.assertRaisesRegex(ValueError, 'E32'):
            Inspector(None,None,None,independent='no parent')

"""Only packet-eligible surfaces can show a vote in the grouped inspector."""
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from collab_consolidation32 import apply
from collab_scene_pipeline import pack, unpack
from inspect_landmark_graph import compact_parents
from inspect_landmark_dashboard import Inspector, annotated_tree


class GroupInspector(TestCase):
    def test_exact_link_only_and_does_not_change_prediction(self):
        edge = dict(a='11',b='4',kind='object')
        tree = dict(links=[edge])
        truth = dict(edge,label='disagree')
        result = annotated_tree(tree,[truth])
        self.assertEqual(result['links'][0]['reference']['label'],'disagree')
        self.assertNotIn('reference',edge)
        for bad in ([],[dict(truth,a='5')],[dict(truth,kind='plane')]):
            with self.assertRaises(ValueError):
                annotated_tree(tree,bad)

    def test_owner_aliases_match_actual_codec_after_filtering(self):
        points = np.column_stack((np.linspace(-.15,.15,24),np.zeros(24),np.ones(24)))
        owners = {'a':None, 'b':'mask:2', 'c':'wall:1', 'd':None, 'e':'e4', 'f':None}
        original = dict(rgb=np.zeros((80,80,3),np.uint8),depth=np.ones((80,80),np.float32),
                        T_local_camera=np.eye(4), K=np.eye(3),
                        surfaces=[dict(local_id=key,entity_id=owner,quality=1.,
                                       points_camera=points[:3] if key=='a' else points)
                                  for key,owner in owners.items()])
        tree = dict(owners={'J':owners,'O':dict(owners,d='e4',b='e4')},aux=['b'])
        with patch('inspect_proposals._raw',return_value=original):
            visible = compact_parents(None,tree,'O')
        self.assertEqual([p['local_id'] for p in visible['surfaces']],['d','e','f'])
        packet = unpack(*pack(apply(original,tree,'O')))
        for saved,shown in zip(packet['surfaces'],visible['surfaces'],strict=True):
            self.assertEqual(saved['entity_id'],shown['entity_id'])
            np.testing.assert_array_equal(saved['points_camera'],shown['points_camera'])

    def test_dont_mix_an_unbound_run_with_grouping(self):
        with self.assertRaisesRegex(ValueError,'E31'):
            Inspector(None,None,None,groups='not a matched source')

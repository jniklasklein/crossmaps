"""One-hop retrospective evidence, not a new identity matcher."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import numpy as np

from inspect_entity import entity_trace


class EntityTraceTests(TestCase):
    def setUp(self):
        # The seed starts ownerless; a later capture groups its track with
        # another native part and a display-only mask. Owner 9 gets reused.
        owners = [
            {'a:55': None, 'a:56': None},
            {'a:55': '9', 'a:22': '9', 'a:maskseg:8': '9'},
            {'a:23': '9'},
            {'b:22': '9', 'b:23': '9', 'b:24': None},
            {'c:55': None, 'c:56': None},
            {'d:55': None},
        ]
        trees, frames, poses = {}, [], {}
        for i, row in enumerate(owners):
            key = str(i)
            aux = [k for k in row if 'maskseg' in k]
            trees[key] = dict(owners={'O': row, 'J': {k: None for k in row}}, aux=aux)
            frames.append(dict(id=key, local=np.eye(4)))
            poses[key] = np.eye(4)
            poses[key][0, 3] = 10 + i
        self.graph = SimpleNamespace(ranked=[0,1,2,3], ranked_links=Mock(side_effect=lambda e:e['links']))
        self.events = [
            dict(q=1, t=3, state='confirmed', links=[('a:22','b:22'), ('a:maskseg:8','b:24')]),
            dict(q=4, t=1, state='later', links=[('c:55','a:55')]),
            dict(q=1, t=5, state='failed', links=[('a:55','d:55')]),
            dict(q=3, t=5, state='confirmed', links=[('b:23','d:55')]),
            dict(q=0, t=5, state='confirmed', links=[('a:55','d:55')])  # hypothetical
        ]
        self.scene = SimpleNamespace(
            index=[0,0,0,1,2,3], frames=frames, trees=trees, deferred={'GC':'GD'},
            summary={k:dict(connected=True) for k in ('GC','CL')},
            pred={k:dict(poses=poses) for k in ('GC','CL')}, events={'GC':self.events},
            graph_replay=Mock(return_value=self.graph),
            parts=lambda i:[dict(id=k, points=[[i,0,1]]) for k in owners[i]])

    def test_exact_track_and_only_direct_supported_links(self):
        data = entity_trace(self.scene, 'GC', 0, 'a:55')
        self.assertEqual([[p['id'] for p in g['parts']] for g in data['groups']],
                         [['a:22','a:55','a:maskseg:8'], ['b:22','b:23'], ['c:55']])
        self.assertTrue(data['groups'][0]['parts'][2]['aux'])
        self.assertEqual([link['check'] for link in data['links']], [1,2])
        self.assertEqual(data['links'][1]['query'], dict(robot=2,part='c:55'))
        self.assertEqual(data['groups'][1]['points'][0], [16,0,1])
        self.assertEqual(self.graph.ranked_links.call_count, 2)

    def test_no_peer_claim_on_disconnected_or_non_layout_method(self):
        self.scene.summary['GC']['connected'] = False
        for arm, expected, x in [('GC',3,0), ('CL',1,10)]:
            data = entity_trace(self.scene, arm, 0, 'a:55')
            self.assertEqual(data['links'], [])
            self.assertEqual(len(data['groups']), 1)
            self.assertEqual(len(data['groups'][0]['parts']), expected)
            self.assertIn([x,0,1], data['groups'][0]['points'])
        self.scene.graph_replay.assert_not_called()

    def test_rejects_part_from_other_frame_or_short_id(self):
        for part in ('55','a:22','c:55'):
            with self.assertRaises(KeyError):
                entity_trace(self.scene,'GC',0,part)

    def test_confirmed_geometry_uses_only_bound_observations(self):
        self.scene.ids = {frame['id']:i for i,frame in enumerate(self.scene.frames)}
        for i,frame in enumerate(self.scene.frames):
            frame['robot'] = str(self.scene.index[i])
        self.scene.identities = dict(GC=[dict(id='S1',since=2,checks=[1,2],members=[
            dict(robot='0',frame='1',part='a:55'),dict(robot='2',frame='4',part='c:55')])])
        trace = entity_trace(self.scene,'GC',0,'a:55')
        row, = trace['shared']['entities']
        self.assertTrue(row['seed'])
        self.assertEqual([[p['id'] for p in g['parts']] for g in row['groups']],
                         [['a:55'],['c:55']])
        self.assertEqual(row['groups'][0]['points'],[[12,0,1]])
        self.assertFalse(entity_trace(self.scene,'GC',1,'a:22')['shared']['entities'][0]['seed'])
        self.assertNotIn('shared',entity_trace(self.scene,'CL',0,'a:55'))

"""Small synthetic streams exercising the causal E30 inspector, no dataset."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from collab_scene_pipeline import pack, unpack
import inspect_landmark_views as views
import inspect_proposals as replay


def example():
    # t4 is the preferred image when it arrives, but is never purchased.
    frames = [dict(id=k, robot=k[0], time=i, local=np.eye(4),
                   global_descriptor=v, feature_space_id='global')
              for i, (k, v) in enumerate([
                  ('t1', [1., 0.]), ('t2', [1., .1]), ('t3', [0., 1.]),
                  ('q0', [1., 0.]), ('q1', [0., 1.]), ('t4', [-.6, .8]), ('q2', [-.6, .8])])]
    targets = [['q0', 't', ['t1', 't2']], ['q1', 't', ['t3', 't1']],
               ['t4', 'q', []], ['q2', 't', ['t3']]]
    # Two vetoes buy context but do not vote. Only the image anchor in
    # the current query makes the first cached challenge possible.
    fits = [dict(q=q, t=t, context=dict(veto=(q == 'q0')), T=np.eye(4).tolist())
            for q, _, keys in targets for t in keys]
    fits[2]['T'][0][3] = .05
    control = deepcopy(targets)
    control[1][2][1] = 't2'
    return frames, dict(CL=dict(queries=control), S=dict(queries=deepcopy(targets)),
                        G=dict(queries=targets, fits=fits, stats=dict(eligible=2, placed=2, swaps=1)))


class InspectorProposalsTest(unittest.TestCase):
    @patch.object(replay, '_announce', lambda frame: frame)
    def test_prefix_slots_veto_and_same_query_prior(self):
        frames, pred = example()
        p = replay.Proposals(frames, pred)
        self.assertEqual(p.trace('q0', 't1')['reason'], 'first_choice')
        self.assertEqual(p.trace('q0', 't2')['reason'], 'context_missing')
        first = p.trace('q1', 't1')
        self.assertEqual((first['anchor'], first['baseline'], first['changed']),
                         ('t3', 't2', True))
        self.assertEqual([k for k, s in first['choices']], ['t2', 't1'])
        self.assertEqual(first['votes'], 1)
        self.assertAlmostEqual(first['placement'][0, 3], .05)
        self.assertEqual(p.trace('q2', 't3')['slot'], 2)
        self.assertEqual(p.trace('q2', 't3')['anchor'], 't4')
        with self.assertRaises(KeyError):
            p.trace('q2', 't4')

    @patch.object(replay, '_announce', lambda frame: frame)
    def test_missing_prior_never_uses_later_fit(self):
        frames, pred = example()
        g = pred['G']
        g['fits'][2]['context']['veto'] = True
        g['fits'][3]['t'] = 't2'
        g['queries'] = pred['S']['queries'] = pred['CL']['queries']
        g['stats'] = dict(eligible=2, placed=1)
        p = replay.Proposals(frames, pred)
        self.assertEqual(p.trace('q1', 't2')['reason'], 'no_prior')
        self.assertEqual(p.trace('q2', 't3')['reason'], 'ranked')

    @patch.object(replay, '_announce', lambda frame: frame)
    def test_mismatch_is_not_silently_explained(self):
        frames, pred = example()
        pred['G']['stats']['placed'] = 1
        with self.assertRaisesRegex(ValueError, 'counts'):
            replay.Proposals(frames, pred)
        pred['S']['queries'][0][2] = []
        with self.assertRaisesRegex(ValueError, 'purchases'):
            replay.Proposals(frames, pred)

    def test_projection_inputs_match_lossless_packet_with_original_part_ids(self):
        xyz = np.column_stack((np.linspace(-.2, .2, 20), np.zeros(20), np.ones(20)))
        surfaces = [dict(local_id=10+i, entity_id=owner, quality=.8)
                    for i, owner in enumerate(('floor:0', None, '1'))]
        meta = dict(id='q0', robot_id='q', feature_space_id='space', surfaces=surfaces)
        data = dict(rgb=np.full((24, 32, 3), [5, 6, 8], np.uint8),
                    depth=np.ones((24, 32), np.float32), K=np.eye(3), T_local_camera=np.eye(4))
        raw = dict(meta, **data, surfaces=[dict(s, points_camera=xyz) for s in surfaces])
        expected = unpack(*pack(raw))
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frame.npz'
            np.savez(path, **data, metadata=json.dumps(meta), global_descriptor=np.arange(4),
                     **{f's{i}_points_camera': xyz for i in range(len(surfaces))})
            digest = sha256(path.read_bytes()).hexdigest()
            frame = views._View(raw, (path, True, digest), (path, digest), 0.)
            actual = replay._view(frame)
            np.testing.assert_array_equal(replay._announce(frame)['global_descriptor'], np.arange(4))
        for field in data:
            np.testing.assert_array_equal(expected[field], actual[field])
        self.assertEqual([s['local_id'] for s in actual['surfaces']], ['11', '12'])
        for a, b in zip(expected['surfaces'], actual['surfaces'], strict=True):
            self.assertEqual(a['entity_id'], b['entity_id'])
            np.testing.assert_array_equal(a['points_camera'], b['points_camera'])


if __name__ == '__main__':
    unittest.main()

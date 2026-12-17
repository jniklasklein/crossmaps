import contextlib
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import indoor_arms28 as study
from test_scene_pipeline27 import frame


class IndoorControls(unittest.TestCase):
    def test_reset_rank_changes_for_query_and_peer_history(self):
        q0 = frame('A', 'a', 0)
        q1 = frame('A', 'b', 1)
        q1['surfaces'][0]['dino'] = [0, 1]
        t0 = frame('B', 'c', 0)
        t1 = frame('B', 'd', 2)
        plans = study.schedule([q0, t0, q1, t1])
        graph, sizes = plans['graph']
        reset, reset_sizes = plans['reset']
        self.assertEqual(study.ARMS['E'], study.ARMS['R'])
        self.assertEqual(sizes, reset_sizes)
        self.assertEqual(list(graph), list(reset))
        # A's new observation borrows a prototype from its earlier view.
        self.assertEqual(graph['b', 'B'], ['c'])
        self.assertEqual(reset['b', 'B'], [])
        # B also benefits from A's history when searching in reverse.
        self.assertEqual(graph['d', 'A'], ['a', 'b'])
        self.assertEqual(reset['d', 'A'], ['a'])
        # Same-clock releases can see one another. Later views cannot backfill.
        self.assertEqual(graph['a', 'B'], ['c'])
        self.assertEqual(graph['c', 'A'], ['a'])

    def test_reset_keeps_byte_identical_packets_and_within_view_grouping(self):
        item = frame('A', 'q', 1)
        surface = item['surfaces'][0]
        item['surfaces'].extend((
            dict(surface, local_id='another', dino=[0, 1], quality=.6),
            dict(surface, local_id='first', entity_id=None, clip=[1, 0]),
            dict(surface, entity_id='wall:5'),
        ))
        index = study._FrameIndex()
        for key in ('q', 'r'):
            packet = study.pipe.encode(dict(item, id=key), 'graph')
            self.assertEqual(key, index.add_encoded(packet))
            self.assertEqual(index.encode(key), packet)
            rows = index._frames[key][1]
            self.assertEqual([x.track for x in rows],
                             [(key, 'e:chair'), (key, 's:first'), (key, 'e:chair')])
            self.assertEqual(index._views('v1', rows[0].track), [rows[0]])
        self.assertEqual(len(index._tracks), 4)

    def test_reset_equals_unique_ids_and_preserves_pose_when_no_recurrence(self):
        fs = [frame(n, f'{n}{i}', i, i*.25) for i in range(2) for n in ('p', 'q')]
        for f in fs:
            f['surfaces'][0]['entity_id'] = f['id']
            if f['arrival_s']:
                f['rgb'] = np.flipud(f['rgb']).copy()
        controls = study.schedule(fs)
        self.assertEqual(controls['graph'], controls['reset'])
        seen = []
        def verify(a, b, **config):
            self.assertEqual(config, study.pipe.VERIFY)
            self.assertNotEqual(a['robot_id'], b['robot_id'])
            np.testing.assert_array_equal(b['rgb'][..., 0], b['rgb'][..., 2])
            seen.append((a['id'], b['id']))
            pose = np.linalg.inv(b['T_local_camera']) @ a['T_local_camera']
            return dict(ok=True, T_target_source=pose)
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(StringIO()):
            out = Path(d)/'study'
            receipt = dict(adapter='fixture')
            with patch.object(study.base.geometry, 'verify_rgbd', side_effect=verify):
                seal = study.run('fixture', fs, receipt, out, workers=1)
                self.assertEqual(len(seen), len(set(seen)))
                self.assertEqual(seal['audit']['uncached'], len(seen))
                read, preds = study.read_predictions(out)
                self.assertEqual(seal, read)
                self.assertEqual(set(preds), set('ABCDER'))
                self.assertTrue(preds['E']['proofs'])
                self.assertEqual(preds['E'], preds['R'])
                # Direct E27 replay on exactly these observations.
                plans = study.base.schedule(fs)
                checks, inv, _ = study.base.measure(fs, plans, {}, 1)
                for k, policy in study.pipe.ARMS.items():
                    e27 = study.base.replay(fs, policy, plans[policy.rank], inv, checks)
                    self.assertEqual(preds[k], json.loads(json.dumps(e27)))
            with self.assertRaises(FileExistsError):
                study.run('fixture', fs, receipt, out)
            (out/'R.json').write_bytes(b'{}')
            with self.assertRaisesRegex(ValueError, 'Modified'):
                study.read_predictions(out)

    def test_batch_bound_and_coverage(self):
        pairs = {(str(i), 'shared') for i in range(300)}
        pairs.update(('same', str(j)) for j in range(300))
        seen = []
        for batch, keys in study._batches(pairs):
            self.assertLessEqual(len(keys), 192)
            self.assertLessEqual(len({t for q,t in batch}), 64)
            self.assertEqual(keys, {k for pair in batch for k in pair})
            seen.extend(batch)
        self.assertEqual(set(seen), pairs)
        self.assertEqual(len(seen), len(pairs))

    def test_frozen_sources(self):
        self.assertIn('indoor_arms28.py', study.sources())
        with patch.object(study.base, 'sources', return_value={}):
            with self.assertRaisesRegex(ValueError, 'Frozen'):
                study.sources()


if __name__ == '__main__':
    unittest.main()

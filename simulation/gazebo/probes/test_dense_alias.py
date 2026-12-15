"""Controls for the E14 duplicate-visit stress test."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import dense_alias as aliases
from mv_replay import cache_key, score
from test_mv_objects import frame


def pose_frame(r):
    f = frame(r,0)
    f['T_local_camera'] = np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,1.4],[0,0,0,1.]])
    return f


class TestAliases(unittest.TestCase):
    def test_stripe_uses_measured_local_height(self):
        f = pose_frame('a')
        f['depth'][48,4] = 0.
        mask = aliases.band(f)
        self.assertFalse(mask[48,4])
        self.assertTrue(mask[48,5])
        self.assertFalse(mask[2,5])
        self.assertFalse(mask[-1,5])
        marked = aliases.stripe(f)
        self.assertTrue(np.all(f['rgb']==110))
        self.assertTrue(np.all(marked['rgb'][mask,2]>110))
        self.assertTrue(np.array_equal(marked['rgb'][~mask],f['rgb'][~mask]))
        for key in ('depth','T_local_camera','surfaces','global_descriptor'):
            self.assertIs(f[key],marked[key])

    def test_same_camera_measurements_can_have_opposite_verdicts(self):
        ref = {'a':np.eye(4).tolist(), 'b':np.eye(4).tolist(), 'c':None}
        dup = aliases.offset(ref, {'b','c'})
        self.assertIsNone(dup['c'])
        self.assertEqual(dup['b'][0][3],9.)
        self.assertEqual(ref['b'][0][3],0.)
        for truth,expected in [(ref,'correct'),(dup,'wrong')]:
            row = dict(records=[dict(ids=[['a'],['b']],T=np.eye(4).tolist())])
            score(row,truth)
            self.assertEqual(row['records'][0]['outcome'],expected)

    def test_treatment_not_exposed_and_budget_unchanged(self):
        frames = [pose_frame(r) for r in ('a','b')]
        labels = {v['id']:np.eye(4).tolist() for v in frames}
        control = dict(order=list(labels),results=dict(first=dict(bytes=1000)))
        calls = []
        def truth():
            calls.append(1)
            return labels
        with tempfile.TemporaryDirectory() as folder, patch.object(aliases, 'E12', Path(folder)), \
                patch.object(aliases,'original',return_value=[('blind',frames,truth)]):
            (Path(folder)/'aria.json').write_text(json.dumps(dict(cases=dict(blind=control))))
            examples = list(aliases.cases(folder))
        self.assertEqual(calls, [])
        self.assertEqual([x[2] for x in examples], [1000]*3)
        _, positive, _, original = examples[0]
        _, clone, _, shifted = examples[1]
        _, painted, _, other = examples[2]
        self.assertEqual(cache_key(positive),cache_key(clone))
        self.assertNotEqual(cache_key(positive),cache_key(painted))
        self.assertIs(positive[0],painted[0])
        self.assertNotEqual(shifted(),original())
        self.assertEqual(other(),shifted())


if __name__ == '__main__':
    unittest.main()

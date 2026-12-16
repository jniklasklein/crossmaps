import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from full_pairs import compare, read_banks, semantic_archive


class FullPairsTests(unittest.TestCase):
    def test_float_packet_framing_and_keys(self):
        row = dict(centre=[1.000000001, 2., 3.], shape=[.65, .25, .1, 1.],
                   embedding=[1., 0.])
        records = {'a': [row], 'ö': []}
        bank, sent = semantic_archive(records, ['ö', 'a'])
        self.assertEqual(list(bank), ['ö', 'a'])
        self.assertEqual(sent, 8*2 + 3 + 4*(7+2))
        self.assertEqual(bank['a'].features[0, 0], 1.)
        with self.assertRaises(ValueError):
            semantic_archive(records, ['a'])

    def test_all_pairs_and_abstentions(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            runs = {'sparkal1': ['z'], 'acl_jackal2': ['x', 'y'], 'acl_jackal': ['a']}
            for name, keys in runs.items():
                folder = root / name
                folder.mkdir()
                index = dict(name=name, sha256=name, centres=[dict(key=k) for k in keys])
                (folder / 'index.json').write_text(json.dumps(index))
                (folder / 'landmarks.json').write_text(json.dumps({k: [] for k in keys}))
            out = root / 'poses.npz'
            compare(root, out, 'semantic')
            with np.load(out, allow_pickle=False) as data:
                np.testing.assert_array_equal(data['keys'], [['a','x'], ['a','y'], ['a','z'],
                                                             ['x','z'], ['y','z']])
                self.assertEqual(json.loads(data['inputs'].item()), {k:k for k in runs})
                self.assertEqual(json.loads(data['archives'].item())['acl_jackal2'], 18)
                for method in ('roman', 'roman_release'):
                    self.assertEqual(data[method].shape, (5, 4, 4))
                    self.assertTrue(np.isnan(data[method]).all())
                    self.assertFalse(data[method+'_n'].any())
            with self.assertRaises(ValueError):
                compare(root, out, 'semantic')
            (root / 'sparkal1' / 'features.json').write_text(json.dumps({'maps':'wrong'}))
            with self.assertRaises(ValueError):
                read_banks(root, 'semantic')

"""Protocol checks for E26, including the shape-only mode."""
import importlib.util
import unittest

import numpy as np

from graph_roman26 import decode, encode, response, semantic
from graph_roman26_eval import arm


class ReleasedUprights(unittest.TestCase):
    def test_wire_roundtrip_and_counts(self):
        for shape_only in (False, True):
            with self.subTest(shape_only=shape_only):
                sz = 7 if shape_only else 775
                v = np.arange(1., sz+1)
                raw = encode('a', [(v,(9,10))], shape_only=shape_only)
                self.assertEqual(len(raw), 4+1+sz*4+2+2*2)
                key, prepared, ids = decode(raw, shape_only=shape_only)
                self.assertEqual(key, 'a')
                np.testing.assert_array_equal(prepared.features[0,:7], v[:7])
                self.assertEqual(ids, [(9,10)])
                with self.assertRaises(ValueError):
                    decode(raw+b'!', shape_only=shape_only)

    def test_empty_snapshot_is_transmitted_but_abstains(self):
        key, a, support = decode(encode('a', []))
        self.assertEqual(response((key,key), {key:(a,support)})['roman'], None)

    def test_descriptor_is_unit_normalized_running_average(self):
        vectors = np.eye(3,768)
        expected = 2*(vectors[0]+vectors[1])/np.sqrt(2)+vectors[2]
        np.testing.assert_allclose(semantic(vectors * [[1], [4], [9]]),
                                   expected/np.linalg.norm(expected))

    def test_future_support_cannot_be_voted(self):
        ordered = [('q','t')]
        frames = {'q':dict(index=5), 't':dict(index=4)}
        fit = dict(T=np.eye(4), support=[[1,4],[1,5]])
        rows = [dict(keys=['q','t'], roman=fit)]
        with self.assertRaises(ValueError):
            arm(rows, ordered, frames)
        fit['support'][1][-1] = 4
        self.assertIs(arm(rows, ordered, frames)[0]['graph'], fit)
        with self.assertRaises(ValueError):
            arm(rows, [('t','q')], frames)

    @unittest.skipUnless(importlib.util.find_spec('clipperpy'), 'requires ROMAN CLIPPER')
    def test_native_solver_orientation_and_support(self):
        xy = np.random.default_rng(26).normal(size=(9,3))*6
        for shape_only in (True, False):
            data = {}
            for name, shift, start in [('q', [1.,2.,3.], 0), ('t', [0.,0.,0.], 10)]:
                rows = [(np.r_[p+shift, [.7,.2,.1,.8], [] if shape_only else v], (start+i,))
                        for i, (p,v) in enumerate(zip(xy,np.eye(9,768)))]
                raw = encode(name, rows, shape_only=shape_only)
                data[name] = decode(raw, shape_only=shape_only)[1:]
            fit = response(('q','t'), data)['roman']
            np.testing.assert_allclose(fit['T'][:3,3], [1.,2.,3.])
            self.assertEqual(fit['support'], [list(range(9)),list(range(10,19))])


if __name__ == '__main__':
    unittest.main()

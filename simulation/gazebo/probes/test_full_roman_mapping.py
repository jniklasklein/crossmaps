"""CPU-only E17 data and mapping checks. No model files or GPU needed."""
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from full_native import convert
from full_roman_mapping import (
    _check, _checked_prediction, _millimetres, _route, _same_captures, load_segments, save_segments,
)


ORIGIN = 1666028148089965343


def frame():
    return dict(robot_id='thoth', stamp_ns=1, K=np.eye(3), T_local_camera=np.eye(4),
                rgb=np.zeros((480, 640, 3), np.uint8), depth=np.ones((480, 640), np.float32))


class MappingInputs(unittest.TestCase):
    def test_depth_conversion_does_not_wrap_distant_points(self):
        x = np.array([np.nan, np.inf, -np.inf, -1, 0, 1.234, 7.5, 65.714])
        z = _millimetres(x)
        self.assertEqual(z.dtype, np.uint16)
        np.testing.assert_array_equal(z, [0, 0, 0, 0, 0, 1234, 7500, 65535])

    def test_route_requires_single_camera_and_monotonic_time(self):
        a = frame()
        b = dict(a, stamp_ns=166666669)
        self.assertEqual([x[0] for x in _route([a, b])], [0., 166666668 * 1e-9])
        for invalid in ([], [a, a], [b, a], [a, dict(b, robot_id='hathor')],
                        [a, dict(b, K=2*a['K'])], [dict(a, depth=np.zeros((240, 320)))]):
            with self.assertRaises(ValueError):
                list(_route(invalid))

    def test_decoded_input_matches_common_bank_byte_for_byte(self):
        a = frame()
        h = sha256()
        for value in (np.int64(ORIGIN), a['rgb'], a['depth'], a['K'], a['T_local_camera']):
            h.update(value.tobytes())
        index = dict(name='thoth', sha256=h.hexdigest())
        stamps = np.array([ORIGIN])
        self.assertIs(list(_same_captures([a], stamps, index))[0], a)
        for invalid in ([], [a, a], [dict(a, robot_id='hathor')], [dict(a, stamp_ns=2)],
                        [dict(a, rgb=a['rgb']+1)], [dict(a, T_local_camera=np.eye(4)*2)]):
            with self.assertRaises(ValueError):
                list(_same_captures(invalid, stamps, index))

    def test_fastsam_failure_is_not_an_empty_detection(self):
        model = Mock(return_value=None)
        model.predictor.results = []
        predict = _checked_prediction(model)
        self.assertIsNone(predict())
        for previous in (None, ['partial result']):
            model.predictor.results = previous
            with self.assertRaisesRegex(RuntimeError, 'FastSAM'):
                predict()
        model.return_value = ['mask']
        self.assertIs(predict(), model.return_value)

    def test_unverified_weights_rejected(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / 'FastSAM-x.pt'
            p.touch()
            with self.assertRaisesRegex(ValueError, 'checksum'):
                _check(p)


def segment(idx=0, size=6, **kwargs):
    row = dict(id=idx, first_seen=0., last_seen=.166666668, linearity=.3,
               planarity=.6, scattering=.1, volume=.5, extent=np.ones(3),
               center=np.array([[1.], [2.], [3.]]), semantic_descriptor=np.ones(768),
               points=np.arange(size*3, dtype=float).reshape(-1, 3))
    return SimpleNamespace(**dict(row, **kwargs))


class NativeConversion(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest = Path(tmp.name)
        self.path = self.dest / 'map.npz'
        self.run = dict(name='thoth', stamps=[ORIGIN, ORIGIN+166666668], sha256='input',
                        motion_hash='motion', diagnostic=dict(raw_manifest='manifest'),
                        centres=[dict(key='thoth_00000', t=ORIGIN, body=np.eye(4))])
        self.meta = dict(owner='thoth', frames=2, origin_ns=ORIGIN, motion_sha256='motion',
                         manifest_sha256='manifest', input_sha256='input')

    def convert(self):
        with patch('full_native.read_run', return_value=self.run):
            convert(self.dest, 'thoth', self.path, self.dest)

    def test_points_times_and_features_round_trip(self):
        rows = [segment(), segment(1, size=2, volume=0)]
        save_segments(self.path, rows, **self.meta)
        saved = load_segments(self.path)
        self.assertEqual(len(saved), 2)
        for orig, recovered in zip(rows, saved, strict=True):
            np.testing.assert_array_equal(recovered.center, orig.center.ravel())
            np.testing.assert_array_equal(recovered.points, orig.points)
            np.testing.assert_array_equal(recovered.semantic_descriptor, orig.semantic_descriptor)
        self.convert()
        folder = self.dest / 'thoth'
        report = json.loads((folder / 'features.json').read_bytes())
        self.assertEqual((report['total'], report['valid']), (2, 1))
        bank = json.loads((folder / 'landmarks.json').read_bytes())
        self.assertEqual(bank['thoth_00000'][0]['centre'], [1., 2., 3.])
        with self.assertRaises(FileExistsError):
            save_segments(self.path, [], **self.meta)

    def test_empty_map_retains_denominator(self):
        save_segments(self.path, [], **self.meta)
        self.assertEqual(load_segments(self.path), [])
        self.convert()
        bank = json.loads((self.dest/'thoth'/'landmarks.json').read_bytes())
        self.assertEqual(bank, {'thoth_00000': []})

    def test_wrong_drive_or_input_cannot_be_substituted(self):
        for key in self.meta:
            self.path = self.dest / (key+'.npz')
            save_segments(self.path, [segment()], **dict(self.meta, **{key: 'wrong'}))
            with self.assertRaisesRegex(ValueError, 'archive'):
                self.convert()

    def test_segment_endpoint_must_be_an_actual_exposure(self):
        save_segments(self.path, [segment(last_seen=.166666667)], **self.meta)
        with self.assertRaisesRegex(ValueError, 'retained capture'):
            self.convert()

    def test_rejects_object_arrays(self):
        with self.assertRaisesRegex(ValueError, 'pickle'):
            save_segments(self.path, [], bad=object())
        self.assertFalse(self.path.exists())


if __name__ == '__main__':
    unittest.main()

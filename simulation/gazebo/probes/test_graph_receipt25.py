"""Small sensor-only checks for ROS bag receipt clock reconstruction."""
import unittest

import numpy as np

from graph_receipt25 import INFO, clock, fifo


T = 1_665_000_000_000_000_000
OFFSET = -180_000_000_000
MS = 1_000_000


def rows(ms, lag):
    headers = T+np.array(ms)*MS
    return np.column_stack((headers, headers+OFFSET+lag*MS))


def fixture():
    # Near-10 Hz RGB-D; first bin contains two observations.
    return {'rgb': rows([0, 100, 300, 400, 500, 600, 700, 800, 900], 15),
            'z': rows([0, 100, 300, 400, 500, 600, 700, 800, 900], 20),
            'imu': rows(np.arange(-5, 1000, 10), 1),
            'odom': rows(np.arange(-10, 1000, 20), 2),
            INFO[0]: rows([0, 100], 1),
            INFO[1]: rows([0, 100], 3)}


class ReceiptClock(unittest.TestCase):
    def test_exact_pairs_first_per_bin_and_receipt_origin(self):
        data = clock(fixture())
        ms = np.array([0, 300, 400, 500, 700, 900])
        np.testing.assert_array_equal(data['t_ns'], T+ms*MS)
        np.testing.assert_array_equal(data['elapsed_ns'], ms*MS)
        np.testing.assert_array_equal(data['release_ns'], data['t_ns'])
        self.assertEqual(data['origin_ns'], T+OFFSET+20*MS)
        np.testing.assert_array_equal(data['imu_ns'], data['t_ns']+5*MS)
        np.testing.assert_array_equal(data['wheel_ns'], data['t_ns']+10*MS)

    def test_prior_unmatched_candidate_requires_timeout_or_depth(self):
        d = fixture()
        d['rgb'] = rows(np.arange(0, 1000, 100), 15)
        data = clock(d)
        self.assertEqual(data['t_ns'][1], T+300*MS)
        self.assertEqual(data['elapsed_ns'][1], 445*MS)
        self.assertEqual(data['elapsed_ns'][2], 445*MS+1)
        d['z'] = np.vstack((d['z'], rows([200], 140)))
        recovered = clock(d)
        self.assertEqual(recovered['t_ns'][1], T+200*MS)
        self.assertEqual(recovered['elapsed_ns'][1], 320*MS)

    def test_expired_late_depth_cannot_rewrite_already_released_bin(self):
        d = fixture()
        d['rgb'] = rows(np.arange(0, 1000, 100), 15)
        baseline = clock(d)
        d['z'] = np.vstack((d['z'], rows([200], 270)))
        changed = clock(d)
        for key in baseline:
            np.testing.assert_array_equal(changed[key], baseline[key])

    def test_only_a_constant_origin_is_removed(self):
        d = fixture()
        baseline = clock(d)
        for stream in d.values():
            stream[:, 1] += 211_000_000_000
        shifted = clock(d)
        for key in ('t_ns', 'elapsed_ns', 'release_ns'):
            np.testing.assert_array_equal(shifted[key], baseline[key])

    def test_leading_unbracketed_image_is_not_origin(self):
        d = fixture()
        d['imu'] = d['imu'][1:]
        data = clock(d)
        self.assertEqual(data['t_ns'][0], T+300*MS)
        self.assertEqual(data['origin_ns'], T+OFFSET+320*MS)
        self.assertEqual(data['elapsed_ns'][0], 0)

    def test_calibration_and_blocked_wheel_and_late_imu(self):
        d = fixture()
        d[INFO[0]][0, 1] = T+OFFSET+30*MS
        # A late wheel predecessor delays two releases despite on-time endpoints.
        d['odom'][5, 1] = T+OFFSET+490*MS
        d['imu'][-10, 1] = T+OFFSET+960*MS
        data = clock(d)
        expected = np.array([10*MS, 470*MS, 470*MS+1, 500*MS, 700*MS, 940*MS])
        np.testing.assert_array_equal(data['elapsed_ns'], expected)
        self.assertTrue(np.all(np.diff(data['elapsed_ns']) > 0))

    def test_no_rate_fit_or_lookahead(self):
        d = fixture()
        d['z'][:, 1] += np.arange(len(d['z']))*3*MS
        data = clock(d)
        self.assertEqual(data['elapsed_ns'][-1], 924*MS)
        end = data['receipt_ns'][3]
        prefix = clock({key: x[x[:, 1] <= end] for key, x in d.items()})
        for key in ('t_ns', 'release_ns', 'elapsed_ns', 'receipt_ns', 'input_ns'):
            np.testing.assert_array_equal(prefix[key], data[key][:4])

    def test_duplicate_or_unknown_order_is_not_silently_sorted(self):
        for headers in ([10, 10], [10, 0]):
            times = rows(headers, 0)
            times[:, 1] = [1, 2]
            with self.assertRaises(ValueError):
                fifo(times)


if __name__ == '__main__':
    unittest.main()

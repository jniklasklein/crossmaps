import unittest
from collections import Counter

import numpy as np

from terminal_sparse_depth import jobs
from terminal_eval import jobs as image_jobs


def view(key, distance):
    return dict(id=key, robot_id=key[0], depth=np.full((48, 64), distance, np.float32),
                K=np.array([[50., 0., 32.], [0., 50., 24.], [0., 0., 1.]]))


class DepthRetrieval(unittest.TestCase):
    def test_depth_ranking_and_ties_without_appearance_or_motion(self):
        frames = [view('a3', 4), view('a2', 2), view('a1', 2), view('b1', 2)]
        self.assertEqual(jobs(frames), [('b1', 'a1'), ('b1', 'a2')])
        frames[-1]['depth'].fill(4)
        self.assertEqual(jobs(frames), [('b1', 'a3'), ('b1', 'a1')])

    def test_peer_budgets_match_image_retrieval_and_see_no_future_frames(self):
        frames = [view(k, 2) for k in ('b0', 'a1', 'a2', 'a3', 'c4', 'd5', 'b6')]
        actual = jobs(frames)
        early = {frame['id'] for frame in frames[:5]}
        self.assertEqual(jobs(frames[:5]), [pair for pair in actual if pair[0] in early])
        self.assertEqual([t for q, t in actual if q == 'd5'], ['a1', 'a2', 'b0', 'c4'])
        for i, frame in enumerate(frames):
            frame.update(global_descriptor=np.eye(len(frames), 384, dtype=np.float32)[i],
                         feature_space_id='compatible', T_local_camera=np.eye(4))
        def counts(schedule):
            return Counter((q, t[0]) for q, t in schedule)
        self.assertEqual(counts(actual), counts(image_jobs(frames)))
        self.assertEqual(jobs(frames), actual)

    def test_refuse_unusable_depth_or_duplicate_ids_instead_of_skipping_jobs(self):
        with self.assertRaisesRegex(ValueError, 'Insufficient depth'):
            jobs([view('a0', 0)])
        with self.assertRaisesRegex(ValueError, 'Duplicate'):
            jobs([view('a0', 1), view('a0', 2)])

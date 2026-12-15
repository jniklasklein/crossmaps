import unittest
from dataset_e2e import full_bag_keyframes


class FullBagScheduleTest(unittest.TestCase):
    def test_interleaved_unequal_tracks_and_endpoints(self):
        rows = [dict(robot_id=r, session_id='one') for i in range(10)
                for r, count in [('a', 1), ('b', 6), ('c', 10)] if i < count]
        indices = full_bag_keyframes(rows, 8)
        self.assertEqual(len(indices), 8)
        for robot in 'abc':
            track = [i for i, row in enumerate(rows) if row['robot_id'] == robot]
            self.assertTrue({track[0], track[-1]} <= indices)
        self.assertEqual(full_bag_keyframes(rows, 512), set(range(len(rows))))

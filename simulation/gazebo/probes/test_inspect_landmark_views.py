"""Fixture-free tests for the read-only E30 camera adapter."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

import inspect_landmark_views as views


PIXELS = dict(rgb=np.array([[[1, 2, 3]]], dtype='u1'), depth=np.array([[2.]], dtype='f4'),
              K=np.eye(3), T_local_camera=np.eye(4))
PARTS = dict(s0_points_camera=np.array([[.1, .2, 2.]]), s1_points_camera=np.empty((0, 3)))
LABELS = [dict(local_id=2, entity_id='plant'), dict(local_id=3, entity_id=None)]


def indoor(root):
    folder = root / 'room0'
    (folder / 'captures').mkdir(parents=True)
    (folder / 'features').mkdir()
    robot, key = 'rover_a', 'rover_a_00000'
    motion = dict(name='room0', status='complete', hz=30, stride=20, K=np.eye(3).tolist(),
                  agents=[dict(robot=robot, frames=1, resets=[], poses=[np.eye(4).tolist()])])
    (folder / 'motion.json').write_text(json.dumps(motion))
    cap = folder / 'captures' / (key + '.npz')
    np.savez(cap, **PIXELS, epoch=0, robot=robot, stamp_ns=10**9, index=12345)
    meta = dict(id=key, robot_id=robot, surfaces=LABELS, input_sha256=views.sim.sha(cap))
    np.savez(folder / 'features' / cap.name, metadata=json.dumps(meta), **PARTS)
    return cap


def gazebo(folder, key, robot, stamp, received, delta=0):
    meta = dict(id=key, source_id=robot, robot_id=robot, stamp_ns=stamp, submap_id='s',
                rgb_stamp_ns=stamp+delta, received_monotonic=received, feature_space_id='test',
                surfaces=LABELS)
    np.savez(folder / ('frame-' + key + '.npz'), metadata=json.dumps(meta), **PIXELS, **PARTS)
    return [robot, 's', stamp]


class InspectorInputs(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_native_rgb_depth_owners_and_release_time(self):
        indoor(self.root)
        row, = views.load_scene('room0', self.root, self.root)
        self.assertEqual(row['time'], 0.)
        self.assertEqual(row['id'], 'rover_a_00000')
        np.testing.assert_array_equal(row['rgb'], PIXELS['rgb'])
        np.testing.assert_array_equal(row['depth'], PIXELS['depth'])
        self.assertIs(row['parts'], row['parts'])
        part, = row['parts']
        self.assertEqual((part['id'], part['owner']), ('2', 'plant'))
        np.testing.assert_array_equal(part['points'], PARTS['s0_points_camera'])
        with self.assertRaisesRegex(ValueError, 'receipt'):
            views.load_scene('room0', self.root, self.root, receipt={'name': 'room1'})

    def test_reject_replaced_capture_before_lazy_decode(self):
        path = indoor(self.root)
        row, = views.load_scene('room0', self.root, self.root)
        path.write_bytes(b'changed')
        with self.assertRaisesRegex(ValueError, 'changed during inspection'):
            _ = row['rgb']

    def test_twin_both_stamps_and_bgr(self):
        name = 'twin_10174_moving'
        run, lo, hi = views.sim.CLIPS[name]
        folder = self.root / 'archived-recordings' / ('benchmark-' + run) / 'evidence'
        folder.mkdir(parents=True)
        gazebo(folder, 'a', 'rover_a', lo, 12.5)
        gazebo(folder, 'b', 'rover_b', hi, 11.)
        gazebo(folder, 'c', 'rover_a', hi, 13., delta=1)
        gazebo(folder, 'd', 'rover_b', lo-1, 10., delta=1)
        rows = views.load_scene(name, self.root, self.root)
        self.assertEqual([(r['id'], r['time']) for r in rows], [('b', 0.), ('a', 1.5)])
        np.testing.assert_array_equal(rows[0]['rgb'], PIXELS['rgb'][..., ::-1])

    def test_maze_uses_only_cutoff_and_no_pair_bank_or_truth(self):
        name = views.MAZE[0]
        folder = self.root / '.runtime/collaboration' / ('benchmark-' + name) / 'evidence'
        folder.mkdir(parents=True)
        stamps = {c*20: gazebo(folder, c*20, 'rover_'+c, 123, 5.) for c in 'bac'}
        del stamps['c'*20]
        (self.root / name).mkdir()
        cutoff = dict(kind='terminal_estimator_geometry', run_id=name, frames=stamps)
        (self.root / name / 'probe-estimator-cutoff.json').write_text(json.dumps(cutoff))
        with patch.object(views.sim, 'APP', self.root):
            rows = views.load_scene(name, self.root, self.root)
        self.assertEqual([r['robot'] for r in rows], ['rover_a', 'rover_b'])
        with self.assertRaisesRegex(ValueError, 'Unknown recorded scene'):
            views.load_scene('../room0', self.root, self.root)


if __name__ == '__main__':
    unittest.main()

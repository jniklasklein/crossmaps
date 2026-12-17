import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

import replica28 as replica


class ReplicaReaderTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.scene = self.base/'Apart-0'
        self.sizes = (1, 2, 1, 2)
        config = patch.dict(replica._RELEASE, {'Apart-0': (6, 1, 2, 0)})
        config.start()
        self.addCleanup(config.stop)
        for j, count in enumerate(self.sizes, 1):
            root = self.scene/f'apart_0_part{j}'
            root.mkdir(parents=True)
            (root/'intrinsics.txt').write_text('320.00000000000006 320 320 240 640 480\n')
            for kind in ('rgb', 'depth'):
                (root/kind).mkdir()
                for i in range(count):
                    (root/kind/f'{i:06d}.png').touch()
        self.first = self.scene/'apart_0_part1'

    def test_blind_inputs_unequal_lengths_and_depth_scale(self):
        # No poses, mesh or labels present. No padding to the longest agent.
        self.assertEqual(replica.agents(self.scene), dict(zip(replica.ROBOTS, self.sizes)))
        bgr = np.full((480, 640, 3), [1, 2, 3], np.uint8)
        z = np.zeros((480, 640), np.uint16)
        z[0, :3] = [0, 1234, 9500]
        self.assertTrue(cv2.imwrite(str(self.first/'rgb/000000.png'), bgr))
        target = self.first/'depth/000000.png'
        self.assertTrue(cv2.imwrite(str(target), z))
        image, depth = replica.read_pair(self.scene, 'rover_a', 0)
        np.testing.assert_array_equal(image, bgr)
        np.testing.assert_allclose(depth[0, :3], [0., 1.234, 9.5])
        self.assertEqual(depth.dtype, np.float32)
        self.assertTrue(cv2.imwrite(str(target), z.astype(np.uint8)))
        with self.assertRaises(ValueError):
            replica.read_pair(self.scene, 'rover_a', 0)

    def test_missing_frame_or_changed_calibration_rejected(self):
        target = self.first/'depth/000000.png'
        target.rename(target.with_name('000001.png'))
        with self.assertRaisesRegex(ValueError, 'frame pairs'):
            replica.agents(self.scene)
        target.with_name('000001.png').rename(target)
        (self.first/'intrinsics.txt').write_text('320 320 320 240 480 640')
        with self.assertRaisesRegex(ValueError, 'calibration'):
            replica.agents(self.scene)

    def test_judge_converts_camera_axes_not_world_or_translation(self):
        for j, count in enumerate(self.sizes, 1):
            rows = [[i/30, j, 2, 3, 0, 0, .707107, .707107] for i in range(count)]
            np.savetxt(self.scene/f'apart_0_part{j}/groundtruth.txt', rows)
        poses = replica.reference(self.scene)
        self.assertEqual(poses['rover_d'].shape, (2, 4, 4))
        np.testing.assert_allclose(poses['rover_d'][1],
            [[0, 1, 0, 4], [1, 0, 0, 2], [0, 0, -1, 3], [0, 0, 0, 1]], atol=1e-8)
        target = self.first/'groundtruth.txt'
        target.write_text('0 0 0 0 0 0 0 0')
        with self.assertRaisesRegex(ValueError, 'quaternion'):
            replica.reference(self.scene)
        target.write_text('0 0 0 0 0 0 0 1\n0.1 0 0 0 0 0 0 1')
        with self.assertRaisesRegex(ValueError, 'one finite pose'):
            replica.reference(self.scene)

    def test_unpack_is_selective_and_never_overwrites(self):
        archive = self.base/'Apart-0.zip'
        with ZipFile(archive, 'w') as z:
            for path in self.scene.rglob('*'):
                if path.is_file():
                    z.write(path, path.relative_to(self.base))
            z.writestr('Apart-0/apart_0_part1/../../outside', b'bad')
            z.writestr('Apart-0/apart_0_part1/semantic/000000.png', b'labels')
        output = self.base/'unpacked'
        with patch.dict(replica._RELEASE, {'Apart-0': (6, 1, 2, archive.stat().st_size)}):
            result = replica.unpack(archive, output)
            self.assertEqual(result['agents'], replica.agents(self.scene))
            self.assertFalse((output/'outside').exists())
            self.assertFalse((output/'Apart-0/apart_0_part1/semantic').exists())
            with self.assertRaises(FileExistsError):
                replica.unpack(archive, output)


if __name__ == '__main__':
    unittest.main()

import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s3e.score import associate, score


class TrajectoryTest(unittest.TestCase):
    def test_interpolation(self):
        gt = np.array([[1, 0, 0, 0], [2, 1, 0, 0], [5, 4, 0, 0]])
        valid, points = associate(np.array([0, 1.5, 3, 5, 6]), gt, 1.5)
        np.testing.assert_array_equal(valid, [False, True, False, True, False])
        self.assertEqual(points[1, 0], .5)

    def test_shift_and_disconnect(self):
        with tempfile.TemporaryDirectory() as work:
            run = Path(work)
            pts = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]])
            gt = run/'ref.txt'
            np.savetxt(gt, np.column_stack((np.arange(1, 5), pts)))
            frames, refs = [], {}
            for robot, shift in [('a', 0), ('b', 2), ('c', None)]:
                refs[robot] = dict(path=gt, tracked_point_in_rectified_camera_m=[0, 0, 0])
                for i, point in enumerate(pts):
                    local = np.eye(4)
                    local[:3, 3] = point
                    world = local.copy()
                    world[0, 3] += shift or 0
                    frames.append(dict(robot_id=robot, session_id='one', stamp_ns=(i+1)*10**9,
                                       T_local_camera=local.tolist(),
                                       T_world_camera=world.tolist() if shift is not None else None))
            (run/'trajectories.json').write_text(json.dumps(frames))
            (run/'connections.json').write_text(json.dumps([{'robot_id': 'a'}]))
            result = score(run, refs, None, 1.5)
            self.assertAlmostEqual(result['b']['local_ate']['rmse_m'], 0)
            self.assertAlmostEqual(result['b']['shared_ate']['rmse_m'], 2)
            self.assertEqual(result['c']['connected_supported'], 0)


class StereoExtractionTest(unittest.TestCase):
    def test_metric_disparity_and_unmatched_counts(self):
        import cv2
        import sqlite3
        from types import SimpleNamespace
        from s3e.prepare import extract

        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            path = root/'alpha.yaml'
            fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_WRITE)
            k = np.array([[200., 0, 160], [0, 200., 50], [0, 0, 1.]])
            for side in ('LEFT', 'RIGHT'):
                for name, value in [('K', k), ('D', np.zeros(5)), ('R', np.eye(3)),
                                    ('P', np.column_stack((k, [-100 if side == 'RIGHT' else 0, 0, 0])))]:
                    fs.write(side + '_' + name, value)
            for name, value in [('LEFT.width', 320), ('LEFT.height', 100),
                                ('Camera.fx', 200.), ('Camera.bf', 20.)]:
                fs.write(name.replace('.', '_'), value)
            fs.release()
            # OpenCV writes underscores but accepts S3E's dotted keys when reading.
            contents = path.read_text()
            for prefix in ('LEFT', 'RIGHT', 'Camera'):
                contents = contents.replace(prefix + '_', prefix + '.')
            path.write_text(contents)
            db = root/'slice.db3'
            stamp = 10**9
            left = np.random.default_rng(42).integers(0, 256, (100, 320), np.uint8)
            right = np.roll(left, -10, axis=1)
            with sqlite3.connect(db) as bag:
                bag.execute('CREATE TABLE topics(id INTEGER, name TEXT, type TEXT)')
                bag.execute('CREATE TABLE messages(id INTEGER PRIMARY KEY, topic_id INTEGER, timestamp INTEGER, data BLOB)')
                for i, (side, img) in enumerate([('left', left), ('right', right)]):
                    bag.execute('INSERT INTO topics VALUES(?,?,?)', (i, f'/Alpha/{side}_camera/compressed',
                                                                     'sensor_msgs/msg/CompressedImage'))
                    for t in ([stamp, stamp*2] if i == 0 else [stamp]):
                        data = t.to_bytes(8, 'little') + cv2.imencode('.png', img)[1].tobytes()
                        bag.execute('INSERT INTO messages(topic_id,timestamp,data) VALUES(?,?,?)', (i, t, data))
            def decode(data):
                seconds, nanos = divmod(int.from_bytes(data[:8], 'little'), 10**9)
                header = SimpleNamespace(stamp=SimpleNamespace(sec=seconds, nanosec=nanos))
                return SimpleNamespace(header=header, data=data[8:])
            meta = extract(db, root, root, {'Alpha': 'a'}, 0, 3, 0, decode)
            self.assertEqual(meta['a']['counts']['paired'], 1)
            self.assertEqual(meta['a']['counts']['unmatched_/Alpha/left_camera/compressed'], 1)
            depth = cv2.imread(str(root/'a'/f'{stamp}-depth.png'), cv2.IMREAD_UNCHANGED)
            self.assertAlmostEqual(np.median(depth[depth > 0]), 2000, delta=20)

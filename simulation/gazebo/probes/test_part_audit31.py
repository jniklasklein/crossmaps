import unittest

import numpy as np

import part_audit31 as audit


class PartAuditTest(unittest.TestCase):
    def test_surface_support_is_disjoint_from_affinity_points(self):
        frame = dict(rgb=np.zeros((32, 32, 3), dtype=np.uint8),
                     depth=np.ones((32, 32), dtype=np.float32), K=np.eye(3))
        xyz = np.array([[x, y, 1.] for x in range(5, 15) for y in range(5, 10)])
        xyz = np.vstack([xyz, xyz[0], [1., 1., 1.], [6., 6., 2.]])
        points, held = audit.dense_points(frame, xyz)
        np.testing.assert_array_equal(points, xyz[:-2])
        reserved = points[np.arange(16) * len(points) // 16]
        self.assertEqual(len(held), len(points)-17)
        self.assertFalse(set(map(tuple, reserved)) & set(map(tuple, held)))

    def test_label_requires_reliable_dominance_with_unknowns(self):
        self.assertEqual(audit.dominant([34]*8+[0, -1]), 34)
        self.assertIsNone(audit.dominant([34]*8+[0, 0, 0]))
        self.assertIsNone(audit.dominant([34]*7))
        self.assertIsNone(audit.dominant([0]*10))
        self.assertIsNone(audit.dominant([34]*5+[35]*5))
        self.assertEqual(audit.agreement(12, 12), 'agree')
        self.assertEqual(audit.agreement(12, 14), 'disagree')
        self.assertEqual(audit.agreement(None, None), 'unknown')

    def test_label_uses_unique_image_pixels(self):
        labels = np.full((32, 32), 13, dtype=np.int32)
        pts = np.array([[10, 5, 1]]*8)
        self.assertIsNone(audit.project(pts, np.eye(3), labels))
        pts[:, 0] += np.arange(8)
        self.assertEqual(audit.project(pts, np.eye(3), labels), 13)

    def test_camera_support_is_symmetric_and_not_object_identity(self):
        a = np.arange(300).reshape(-1, 3).astype(float)
        for b, expected in ((a[:7], 'unknown'), (a[:10], 'unknown'),
                            (a[:25]+.01, 'support'), (a+.1, 'disjoint')):
            self.assertEqual(audit.geometry(a, b), expected)
            self.assertEqual(audit.geometry(b, a), expected)

    def test_repeated_parts_do_not_count_as_new_instance_ids(self):
        base = dict(old=True, expanded=False, geometry='support', scene='maze',
                    check=1, label='agree', query=3)
        rows = [base, dict(base, old=False), dict(base, check=2, old=False, expanded=True),
                dict(base, scene='second', old=False)]
        result = audit.summary(rows)
        self.assertEqual(result['control']['total'], 1)
        self.assertEqual(result['added']['total'], 3)
        self.assertEqual(result['size']['total'], 1)
        self.assertEqual(result['treatment']['ids_per_check'], 3)
        self.assertEqual(result['treatment']['ids_per_scene'], 2)


if __name__ == '__main__':
    unittest.main()

"""Transfer protocol checks without Gazebo, ROS or any prior recording."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

import annex_capture as capture
import annex_transfer as transfer


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.folder = Path(temp.name)
        path, cls.rooms, cls.mounts = transfer.build(cls.folder)
        cls.world = ET.parse(path).find("world")
        cls.route = list(transfer.survey(cls.rooms))
        cls.protocol = json.loads((cls.folder/"transfer.json").read_text())

    def test_protocol_and_disjoint_paths(self):
        self.assertEqual(len(self.rooms), 17)
        self.assertNotEqual(capture.SEED, transfer.SEED)
        expected = [("rover_b", 0, i) for i in range(6)] + [("rover_a", 0, i) for i in range(8)]
        expected += [("rover_b", block, i) for block in (1, 3, 4, 5, 8, 11) for i in range(4)]
        self.assertEqual([(name, room["id"], i) for name, room, i, _ in self.route], expected)
        for kind, blocks in (("similar", transfer.SIMILAR), ("varied", transfer.VARIED)):
            self.assertTrue(all(self.rooms[block]["kind"] == kind for block in blocks))
        poses = np.stack([p for *_, p in self.route])
        self.assertTrue(np.all(np.diff(poses[:6, 0, 3]) > 0))
        self.assertTrue(np.all(np.diff(poses[6:14, 0, 3]) < 0))
        self.assertEqual(len(np.unique(poses, axis=0)), 38)
        self.assertTrue(np.all((poses[:, 1, 3] > 1.5) & (poses[:, 1, 3] < 2.4)))
        self.assertTrue(np.all(poses[:, 1, 0] > .90))
        original = {p.tobytes() for *_, p in capture.survey(self.rooms)}
        self.assertFalse(any(p.tobytes() in original for p in poses))
        np.testing.assert_array_equal(poses, [p for *_, p in transfer.survey(self.rooms)])
        # Equal relative camera positions across distractor families.
        for block, start in zip((1, 3, 4, 5, 8, 11), range(14, 38, 4)):
            ref = poses[[0, 2, 3, 5]].copy()
            ref[:, 0, 3] += 5*block
            np.testing.assert_allclose(poses[start:start+4], ref, atol=1e-12)

    def test_close_twin_and_single_rigid_prop(self):
        def model(name):
            return self.world.find(f"model[@name='{name}']")

        def visuals(name):
            return {v.get("name"): ET.tostring(v).strip() for v in model(name).findall("link/visual")}

        self.assertEqual(model(transfer.TOOL).findtext("static"), "false")
        self.assertEqual(model(transfer.TOOL).findtext("link/gravity"), "false")
        self.assertEqual(len(visuals(transfer.TOOL)), 7)
        self.assertFalse(model("display_0").findall("link/collision[@name='tool_chest']"))
        np.testing.assert_allclose(transfer._pose(model(transfer.TOOL))[:3],
                                   self.protocol["toolbox_before"])
        np.testing.assert_allclose(np.subtract(self.protocol["toolbox_after"],
                                               self.protocol["toolbox_before"]), [.49, -.26, 0.])
        np.testing.assert_allclose(transfer._pose(model("display_5"))[:3],
                                   transfer._pose(model("display_0"))[:3] + [25., 0., 0.])
        reference = visuals("display_0")
        reference.update(visuals(transfer.TOOL))
        self.assertEqual(reference, visuals("display_5"))

        def suite(i, cases):
            return {k:v for k, v in visuals(f"suite_{i}").items() if k.startswith("case_") == cases}

        self.assertEqual(suite(0, False), suite(5, False))
        stocks = [suite(i, True) for i in (0, *transfer.SIMILAR)]
        self.assertTrue(all(stocks))
        self.assertEqual(len({tuple(stock.items()) for stock in stocks}), 5)

    def test_only_one_move_before_first_a_and_hooks_restored(self):
        driver = (capture.build, capture.survey, capture.SEED)

        def fake_driver(folder, limit):
            self.assertEqual(capture.SEED, transfer.SEED)
            for name, _, _, pose in capture.survey(self.rooms):
                capture.place({}, name, pose)
            raise KeyboardInterrupt

        with patch.object(capture, "place") as place, patch.object(capture, "run", fake_driver):
            with self.assertRaises(KeyboardInterrupt):
                transfer.run(self.folder)
            self.assertIs(capture.place, place)
            self.assertEqual((capture.build, capture.survey, capture.SEED), driver)
            order = [name for name, *_ in self.route]
            order.insert(6, transfer.TOOL)
            self.assertEqual([call.args[1] for call in place.call_args_list], order)
            np.testing.assert_allclose(place.call_args_list[6].args[2][:3, 3],
                                       self.protocol["toolbox_after"])

    def test_toolbox_depth_audit_fails_if_command_did_not_take_effect(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            (path/"captures").mkdir()
            (path/"transfer.json").write_text(json.dumps(self.protocol))
            K = np.array([[230., 0., 200.], [0., 230., 120.], [0., 0., 1.]])
            truth = {}
            for moved in (False, True):
                for n, (robot, _, _, target) in enumerate(self.route[:14]):
                    world = target @ self.mounts[robot]
                    truth[str(n)] = dict(kind="reference", T_world_camera=world.tolist())
                    xyz = self.protocol["toolbox_after" if moved and n >= 6 else "toolbox_before"]
                    point = np.asarray(xyz) + [-.57, -.665, .142]
                    camera = np.linalg.solve(world, [*point, 1.])[:3]
                    x, y, _ = np.rint(K @ camera / camera[2]).astype(int)
                    depth = np.zeros((240, 400), dtype=np.float32)
                    if 5 <= x < 395 and 5 <= y < 235:
                        depth[y-5:y+6, x-5:x+6] = camera[2]
                    np.savez(path/"captures"/f"{n}.npz", robot=robot, depth=depth, K=K)
                (path/"truth.json").write_text(json.dumps(truth))
                if not moved:
                    with self.assertRaisesRegex(ValueError, "movement not confirmed"):
                        transfer.check(path)
                else:
                    self.assertGreaterEqual(min(transfer.check(path).values()), 3)


if __name__ == "__main__":
    unittest.main()

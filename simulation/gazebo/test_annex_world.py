import math
from pathlib import Path
import tempfile
import unittest
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

from annex_world import populate
from test_maze_world import boxes, samples


class AnnexTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        assets = tempfile.TemporaryDirectory()
        cls.addClassCleanup(assets.cleanup)
        cls.world = ET.Element("world")
        cls.rooms = populate(cls.world, assets.name)
        cls.assets = assets.name

    def test_repeatable_build_and_offline_assets(self):
        repeat = ET.Element("world")
        self.assertEqual(self.rooms, populate(repeat, self.assets))
        self.assertEqual(ET.tostring(self.world), ET.tostring(repeat))
        for node in self.world.findall("model"):
            self.assertEqual(node.findtext("static"), "true")
            for tag in ("visual", "collision"):
                names = [e.get("name") for e in node.findall("link/"+tag)]
                self.assertEqual(len(names), len(set(names)))
        for field in ("uri", "albedo_map", "normal_map", "roughness_map"):
            paths = {e.text for e in self.world.iter(field)}
            self.assertTrue(paths)
            for uri in paths:
                path = urlparse(uri)
                self.assertEqual(path.scheme, "file")
                self.assertTrue(Path(unquote(path.path)).is_file())

    def test_same_camera_path_and_separate_stock(self):
        self.assertEqual([r["kind"] for r in self.rooms],
                         ["reference"] + ["similar", "varied"] * 8)
        self.assertEqual(len(self.rooms[0]["poses"]), 4)
        layouts, inventories = set(), set()
        for i, room in enumerate(self.rooms):
            self.assertEqual(room["id"], i)
            for (x,y,yaw), base in zip(room["poses"], self.rooms[0]["poses"]):
                self.assertAlmostEqual(x - base[0], i*5.)
                self.assertEqual([y,yaw], base[1:])
                self.assertGreater(math.sin(yaw), .95)
            suite = self.world.find(f"model[@name='suite_{i}']/link")
            rack = [ET.tostring(v) for v in suite.findall("visual")
                    if v.get("name").startswith(("stile_", "shelf_"))]
            if room["kind"] == "varied":
                self.assertFalse(rack)
                continue
            self.assertEqual(len(rack), 9)
            layouts.add(tuple(rack))
            inventories.add(tuple(ET.tostring(v) for v in suite.findall("visual")
                                  if v.get("name").startswith("case_")))
        self.assertEqual(len(layouts), 1)
        self.assertEqual(len(inventories), 9)

    def test_corridor_doors_and_sweep_clear_for_rover(self):
        obstacles = [(a,b) for _,_,a,b in boxes(self.world) if a[2] < .42 and b[2] > 0]
        paths = [[(-40., -1.25), (40., -1.25)]]
        for i, room in enumerate(self.rooms):
            x = (i-8)*5.
            paths.append([(x,-1.25), (x,1.)] + [p[:2] for p in room["poses"]])
        for path in paths:
            for start, end in zip(path, path[1:]):
                for x,y in samples(start,end,step=.1):
                    for a,b in obstacles:
                        if a[0]-.4 < x < b[0]+.4 and a[1]-.4 < y < b[1]+.4:
                            self.fail(f"Blocked path at {(x,y)} by {a,b}")


if __name__ == "__main__":
    unittest.main()

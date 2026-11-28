"""Opt-in Ogre2 regression: actual registered RGB/depth pixels, not XML alone.

CROSSMAPS_GZ_RENDER_TEST=1 python -m unittest discover -s simulation/gazebo -p test_camera_render_native.py
Requires Gazebo and the .build/gz_capture helper. No ROS, dashboard, live
world, motion or recording: this test owns a private transport partition.
"""
import json
import os
import select
import subprocess
import sys
import tempfile
import time
import unittest
import uuid
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from bridge_codec import LatestRgbdPair, image_array
from generate_world import build
from run import HERE, environments, stop_owned


@unittest.skipUnless(os.environ.get("CROSSMAPS_GZ_RENDER_TEST") == "1", "opt-in Gazebo GPU render")
class NativeCameraRangeTests(unittest.TestCase):
    def test_color_is_visible_beyond_depth_range(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            # Use the real production sensor, including the lens and clip planes.
            production = ET.parse(build(folder / "generated", camera_width=640))
            sensor = production.find(".//model[@name='rover_a']//sensor[@name='rgbd']")
            self.assertIsNotNone(sensor)
            sensor.find("pose").text = "0 0 0 0 0 0"
            sdf = ET.fromstring("""<sdf version="1.9"><world name="optics">
                <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
                <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors"><render_engine>ogre2</render_engine></plugin>
                <scene><ambient>0.6 0.6 0.6 1</ambient><background>0.9 0.9 0.9 1</background></scene>
                <model name="tripod"><static>true</static><link name="lens"/></model>
                </world></sdf>""")
            world = sdf.find("world")
            world.find("model/link").append(sensor)
            for name, pose, size, color in [
                ("near_red", "4 1.3 0 0 0 0", "0.1 1.5 1.5", "0.8 0.03 0.03 1"),
                ("far_green", "12 -2.5 0 0 0 0", "0.1 5 4", "0.03 0.8 0.03 1"),
            ]:
                world.append(ET.fromstring(f"""<model name="{name}"><static>true</static><pose>{pose}</pose><link name="link">
                    <visual name="target"><geometry><box><size>{size}</size></box></geometry>
                    <material><ambient>{color}</ambient><diffuse>{color}</diffuse><emissive>{color}</emissive></material>
                    </visual></link></model>"""))
            path = folder / "optics.sdf"
            ET.ElementTree(sdf).write(path, encoding="utf-8", xml_declaration=True)
            env, _ = environments(sys.executable, folder)
            env["GZ_PARTITION"] = "crossmaps_sim_camera_test_" + uuid.uuid4().hex
            children = []
            with (folder / "gazebo.log").open("wb") as log:
                try:
                    for name, cmd in [("renderer", ["gz", "sim", "-s", "-r", str(path)]),
                                      ("capture", [str(HERE / ".build" / "gz_capture"), "rover_a", "/unused_test_clock"])]:
                        child = subprocess.Popen(cmd, env=env, start_new_session=True,
                            stdin=subprocess.PIPE if name == "capture" else subprocess.DEVNULL,
                            stdout=subprocess.PIPE if name == "capture" else log, stderr=log,
                            bufsize=0)
                        children.append((name, child))
                    capture = children[-1][1]
                    join = LatestRgbdPair()
                    # Read chunks, not buffered readline+select (which can hide
                    # the last complete packet already in a Python buffer).
                    pending = bytearray()
                    deadline = time.monotonic() + 35.
                    while time.monotonic() < deadline and all(p.poll() is None for _, p in children):
                        if not select.select([capture.stdout], [], [], .5)[0]:
                            continue
                        block = os.read(capture.stdout.fileno(), 65536)
                        if not block:
                            break
                        pending.extend(block)
                        while (end := pending.find(b"\n")) >= 0:
                            msg = json.loads(pending[:end]); del pending[:end+1]
                            if msg["kind"] in ("rgb", "depth"):
                                join.add(msg["kind"], msg["message"])
                        pair = join.take_latest()
                        if pair is None:
                            continue
                        b, g, r = np.moveaxis(image_array(pair[0]).astype(np.int16), 2, 0)
                        depth = image_array(pair[1], depth=True)
                        red = (r > g+50) & (r > b+50)
                        green = (g > r+50) & (g > b+50)
                        if red.mean() < .01:  # allow first blank warm-up frame
                            continue
                        self.assertGreater(green.mean(), .01, "12 m target was clipped out of RGB")
                        self.assertAlmostEqual(float(np.median(depth[red])), 3.95, delta=.1)
                        self.assertGreater(np.isposinf(depth[green]).mean(), .99,
                                           "12 m target invented a depth measurement")
                        return
                    self.fail("No rendered RGB-D target pair. " + (folder/"gazebo.log").read_text(errors="replace")[-800:])
                finally:
                    stop_owned(children, grace=3.)
                    for _, process in children:
                        for stream in (process.stdin, process.stdout):
                            if stream:
                                stream.close()

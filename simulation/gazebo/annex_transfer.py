"""Held-out Annex transfer: new inventory, new paths, one displaced toolbox.

Run with the simulation Python and a NEW output directory. Once truth.json
exists, use --check on that directory to audit the change in measured depth.
This script does not read prior results or choose poses from verifier scores.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np

import annex_capture as capture
import annex_world as annex
from scene_geometry import Room


SEED = 1736843
SIMILAR = (1, 3, 5, 11)
VARIED = (4, 8)
TWIN = 5
TOOL = "transfer_toolbox"
SHIFT = (.49, -.26, 0.)


def survey(rooms):
    """Same jitter for B in each room; A starts from the opposite side."""
    rng = np.random.default_rng(SEED)
    for robot, n in (("rover_b", 6), ("rover_a", 8)):
        offsets = rng.uniform([-.09, -.08, -.085], [.09, .08, .085], (n, 3))
        if robot == "rover_a":
            offsets[:, 1] -= .19
        indices = range(n) if robot == "rover_b" else reversed(range(n))
        for i, t in enumerate(indices):
            yield robot, rooms[0], i, _stop(rooms[0], t/(n-1), offsets[i])
        if robot == "rover_b":
            library_offsets = offsets
    for block in sorted(SIMILAR + VARIED):
        for i, t in enumerate((0, 2, 3, 5)):
            yield "rover_b", rooms[block], i, _stop(rooms[block], t/5, library_offsets[t])


def _stop(room, fraction, jitter):
    poses = np.asarray(room["poses"])
    ts = np.linspace(0., 1., len(poses))
    return capture.transform(*([np.interp(fraction, ts, col) for col in poses.T] + jitter))


def _pose(model):
    return np.fromstring(model.findtext("pose"), sep=" ")


def _write_pose(model, values):
    model.find("pose").text = " ".join(map(str, values))


def build(folder):
    path, rooms, mounts = _original_build(folder)
    tree = ET.parse(path)
    world = tree.find("world")
    geometry = Room(world, folder/"assets", annex.load_materials())
    # Keep architecture, side props and lighting. Replace only the cases and
    # their handles. Room 5 also repeats the B-reference foreground exactly.
    for block in (0, *SIMILAR):
        suite = world.find(f"model[@name='suite_{block}']/link")
        for visual in suite.findall("visual"):
            if visual.get("name").startswith("case_"):
                suite.remove(visual)
        stock = ET.Element("link")
        annex._archive(geometry, stock, SEED + block)
        suite.extend(v for v in stock.findall("visual") if v.get("name").startswith("case_"))
    twin = world.find(f"model[@name='display_{TWIN}']")
    twin_pose = _pose(twin)
    twin_pose[0] = _pose(world.find(f"model[@name='suite_{TWIN}']"))[0]
    _write_pose(twin, twin_pose)
    reference = world.find("model[@name='suite_0']/link")
    satchel = reference.find("visual[@name='satchel']")
    twin_case = world.find(f"model[@name='suite_{TWIN}']/link/visual[@name='satchel']")
    for tag in ("ambient", "diffuse"):
        twin_case.find("material/"+tag).text = satchel.findtext("material/"+tag)

    # A rigid gravity-free body like the survey cameras: set_pose can move
    # all seven visuals together, without contact dynamics moving anything.
    display = world.find("model[@name='display_0']")
    xyz = _pose(display)[:3]
    body = geometry.model(TOOL, xyz)
    world.find(f"model[@name='{TOOL}']/static").text = "false"
    ET.SubElement(body, "gravity").text = "false"
    link = display.find("link")
    for child in list(link):
        if child.get("name", "").startswith(("tool_chest", "chest_")):
            link.remove(child)
            if child.tag == "visual":
                body.append(child)
    ET.indent(tree)
    tree.write(path, encoding="utf-8", xml_declaration=True)
    protocol = dict(seed=SEED, similar=SIMILAR, varied=VARIED, twin=TWIN,
                    toolbox_before=xyz.tolist(), toolbox_after=(xyz+SHIFT).tolist())
    (folder/"transfer.json").write_text(json.dumps(protocol, indent=2))
    return path, rooms, mounts


_original_build = capture.build


def run(folder, limit=0):
    # Keep the original capture driver, calibration, per-block local gauges,
    # telemetry checks and file format. Restore its hooks even on Ctrl-C.
    place_camera = capture.place
    moved = False

    def place(env, name, target):
        nonlocal moved
        if name == "rover_a" and not moved:
            after = json.loads((folder/"transfer.json").read_text())["toolbox_after"]
            command = np.eye(4)
            command[:3, 3] = after
            place_camera(env, TOOL, command)
            moved = True
        place_camera(env, name, target)

    with patch.multiple(capture, SEED=SEED, build=build, survey=survey, place=place):
        capture.run(folder, limit)


def check(folder):
    """Evaluation-only: the pose command alone is not proof the prop moved."""
    protocol = json.loads((folder/"transfer.json").read_text())
    truth = json.loads((folder/"truth.json").read_text())
    hits = {"rover_b": 0, "rover_a": 0}
    for stem, row in truth.items():
        if row["kind"] != "reference":
            continue
        with np.load(folder/"captures"/(stem+".npz"), allow_pickle=False) as data:
            robot = str(data["robot"].item())
            phase = "before" if robot == "rover_b" else "after"
            # Centre of the front face in the toolbox model's local frame.
            point = np.asarray(protocol["toolbox_"+phase]) + (-.57, -.665, .142)
            camera = np.linalg.solve(row["T_world_camera"], [*point, 1.])[:3]
            depth = data["depth"]
            u, v, _ = np.rint(data["K"] @ camera / camera[2]).astype(int)
            if 2 <= v < depth.shape[0]-2 and 2 <= u < depth.shape[1]-2:
                measured = np.median(depth[v-2:v+3, u-2:u+3])
                if abs(measured-camera[2]) < .05:
                    hits[robot] += 1
    if min(hits.values()) < 3:
        raise ValueError(f"Toolbox movement not confirmed by measured depth: {hits}")
    return hits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--limit", type=int, default=0, help="smoke test: first N captures")
    mode.add_argument("--check", action="store_true", help="audit recorded toolbox movement only")
    args = parser.parse_args()
    if args.check:
        print(check(args.out.resolve()))
    else:
        try:
            run(args.out.resolve(), args.limit)
        except KeyboardInterrupt:
            pass

"""Renderer-independent properties of the controlled twin-room experiment."""
import copy
import hashlib
import json
import math
from pathlib import Path
import struct
import tempfile
from types import SimpleNamespace
import unittest
import xml.etree.ElementTree as ET
import zlib

from generate_world import build


def pose(node):
    return [float(v) for v in node.findtext("pose", "0 0 0 0 0 0").split()]


def geometry(model, kind):
    return [(part.get("name"), pose(part), ET.tostring(part.find("geometry")))
            for part in model.findall("link/"+kind)]


def xy_obstacles(world):
    # These static objects are axis-aligned boxes or rotated a quarter turn.
    for model in world.findall("model"):
        if model.findtext("static") != "true":
            continue
        x,y,_,_,_,yaw = pose(model)
        for col in model.findall("link/collision"):
            dx,dy,z,roll,pitch,local_yaw = pose(col)
            assert roll == pitch == local_yaw == 0
            sx,sy,sz = map(float,col.findtext("geometry/box/size").split())
            if z+sz/2 < .025 or z-sz/2 > .38:
                continue
            c,s = math.cos(yaw),math.sin(yaw)
            ox,oy = x+c*dx-s*dy,y+s*dx+c*dy
            hx,hy = (abs(c)*sx+abs(s)*sy)/2,(abs(s)*sx+abs(c)*sy)/2
            yield (ox-hx,oy-hy,ox+hx,oy+hy,model.get("name"),col.get("name"))


class BenchmarkWorldTests(unittest.TestCase):
    def test_text_only_changes_exactly_letter_pixels_and_not_protocol(self):
        from benchmark_manifest import experiment
        from run import CONFIG, ROOT

        def pixels(path):
            png = path.read_bytes()
            width,height,depth,kind = struct.unpack_from(">IIBB",png,16)
            self.assertIn((width,height),[(512,192),(1024,1024)])
            self.assertEqual((depth,kind),(8,2))
            offset, payload = 8, bytearray()
            while offset < len(png):
                n = struct.unpack_from(">I",png,offset)[0]
                if png[offset+4:offset+8]==b'IDAT':
                    payload.extend(png[offset+8:offset+8+n])
                offset += 12+n
            p = zlib.decompress(payload)
            stride = 1+width*3
            self.assertEqual(len(p),height*stride)
            self.assertFalse(any(p[::stride]))  # Generator uses unfiltered RGB8.
            return b''.join(p[i+1:i+stride] for i in range(0,len(p),stride))

        with tempfile.TemporaryDirectory() as temp:
            logs=Path(temp)
            worlds,hashes={},set()
            for arm in ["identical","text-only","distinct","paint-only","text-and-paint"]:
                sdf = build(logs/"world", scenario="benchmark", appearance=arm)
                worlds[arm] = ET.parse(sdf).getroot()
                scene=sdf.with_name("scene.json")
                manifest=json.loads(scene.read_text())["benchmark"]
                self.assertEqual(manifest["room_signs"]["east_suite"],
                                 "ARCHIVE" if arm in ("paint-only","identical") else "BIO LAB")
                args=SimpleNamespace(appearance=arm,retrieval_mode="multicue",noise_seed=42,
                                     sensor_profile="clean",camera_width=640,render_engine="ogre2")
                experiment(args,scene,CONFIG,ROOT,logs)
                hashes.add(json.loads(scene.read_text())["benchmark"]["experiment"]["protocol_hash"])
            self.assertEqual(len(hashes),1)
            # Adding paint changes precisely six east-suite albedo pointers;
            # all geometry/UV, including the sign, and even roughness/normal
            # maps stay untouched in both matched treatment comparisons.
            for painted,control in (("paint-only","identical"),("text-and-paint","text-only")):
                clone=copy.deepcopy(worlds[painted])
                for name in ("east","west","south","north_left","north_right","privacy_screen"):
                    key=f"world/model[@name='east_suite']/link/visual[@name='{name}']/material/pbr/metal/albedo_map"
                    target=clone.find(key)
                    self.assertTrue(target.text.endswith("teal_white_plaster_02.png"))
                    self.assertTrue(worlds[control].findtext(key).endswith("white_plaster_02_diff_1k.jpg"))
                    target.text=worlds[control].findtext(key)
                self.assertEqual(ET.tostring(clone),ET.tostring(worlds[control]))
            rgb=pixels(logs/"world/assets/teal_white_plaster_02.png")
            channels=[rgb[i::3] for i in range(3)]
            means=[sum(c)/len(c) for c in channels]
            self.assertGreater(means[1]-means[0],70)
            self.assertGreater(means[2]-means[0],50)
            self.assertGreater(len(set(channels[1])),100)  # Photographic tonal detail survived.
            # Match the entire SDF byte-for-byte after replacing ONE pointer.
            # Both slots address the same side of the plate with the same UVs.
            key="world/model[@name='east_suite']/link/visual[@name='printed_nameplate']/material/pbr/metal/albedo_map"
            target=worlds["text-only"].find(key)
            self.assertTrue(target.text.endswith("archive_biolab_nameplate.png"))
            target.text=worlds["identical"].findtext(key)
            self.assertEqual(ET.tostring(worlds["text-only"]),ET.tostring(worlds["identical"]))
            assets=logs/"world/assets"
            original, new, bio = [pixels(assets/(k+"_nameplate.png")) for k in
                                  ("archive","archive_biolab","biolab")]
            changes=[0,0]
            for p in range(512*192):
                xy=p%512,p//512
                index=0 if 43<=xy[0]<463 and 26<=xy[1]<96 else 1 if 44<=xy[0]<332 and 139<=xy[1]<167 else None
                start=3*p
                a,b,c=(im[start:start+3] for im in (original,new,bio))
                if index is not None:
                    glyph=bytes((248,246,232) if index==0 else (239,235,219))
                    self.assertEqual(b==glyph,c==glyph)  # BIO LAB glyph mask.
                    self.assertTrue(b in (bytes((59,31,25)),glyph))  # Archive background.
                if a!=b:
                    self.assertIsNotNone(index)
                    changes[index]+=1
            self.assertTrue(all(n>100 for n in changes))

    def test_paired_ablation_changes_only_materials(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            def build_variant(factor):
                world = ET.parse(build(root,scenario="benchmark",appearance=factor)).getroot().find("world")
                return world,json.loads((root/"scene.json").read_text())["benchmark"]
            distinct,d = build_variant("distinct")
            identical,i = build_variant("identical")
            self.assertEqual(d["phases"],i["phases"])
            self.assertEqual(d["route_sha256"],i["route_sha256"])
            self.assertEqual(d["spawns"],i["spawns"])
            self.assertEqual(distinct.get("name"),"crossmaps_lab")
            for world in [distinct,identical]:
                clones = [world.find(f"model[@name='{name}']") for name in ("west_suite","east_suite")]
                for kind in ("visual","collision"):
                    self.assertEqual(geometry(clones[0],kind),geometry(clones[1],kind))
            def mats(world, room):
                return [ET.tostring(m) for m in world.findall(f"model[@name='{room}']/link/visual/material")]
            self.assertNotEqual(mats(distinct,"west_suite"),mats(distinct,"east_suite"))
            self.assertEqual(mats(identical,"west_suite"),mats(identical,"east_suite"))
            expected = copy.deepcopy(distinct)
            actual = copy.deepcopy(identical)
            for tree in (expected,actual):
                for visual in tree.findall(".//visual"):
                    for mat in visual.findall("material"):
                        visual.remove(mat)
            self.assertEqual(ET.tostring(expected),ET.tostring(actual))
            self.assertNotEqual((root/"assets/biolab_nameplate.png").read_bytes(),(root/"assets/archive_nameplate.png").read_bytes())
            for mesh in distinct.findall(".//mesh/uri"):
                self.assertTrue(Path(mesh.text.removeprefix("file://")).is_file())
            # Second build uses an existing output path and remains deterministic.
            repeat,manifest = build_variant("distinct")
            self.assertEqual(manifest,d)
            self.assertEqual(ET.tostring(repeat),ET.tostring(distinct))

    def test_separate_occluded_starts_and_drivable_routes(self):
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            world = ET.parse(build(folder,scenario="benchmark")).getroot().find("world")
            manifest = json.loads((folder/"scene.json").read_text())["benchmark"]
            obstacles = list(xy_obstacles(world))
            phases = manifest["phases"]
            self.assertEqual(hashlib.sha256(json.dumps(phases,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                             manifest["route_sha256"])
            self.assertEqual([p["kind"] for p in phases].count("rendezvous"),2)
            self.assertEqual(phases[0]["kind"],"alias_negative")
            self.assertGreaterEqual(phases[0]["dwell_s"],20)
            seen_holds = set()
            for robot in ("rover_a","rover_b"):
                start = manifest["spawns"][robot]
                initial_sdf = pose(world.find(f"model[@name='{robot}']"))
                self.assertEqual(start,[initial_sdf[0],initial_sdf[1],initial_sdf[5]])
                self.assertEqual(phases[0]["routes"][robot],[start])
                xy = start[:2]
                # All rays towards the doorway (the only path from a room into
                # the gallery) hit its privacy screen before the opening.
                suite = "west_suite" if robot=="rover_a" else "east_suite"
                boxes = {part:(l,b,r,t) for l,b,r,t,owner,part in obstacles if owner==suite}
                front_of_exit = boxes["north_left"][1]
                screen_l,screen_y,screen_r,_ = boxes["privacy_screen"]
                self.assertLess(start[1],screen_y); self.assertLess(screen_y,front_of_exit)
                for edge in (boxes["north_left"][2],boxes["north_right"][0]):
                    t = (screen_y-start[1])/(front_of_exit-start[1])
                    projected = start[0]+(edge-start[0])*t
                    self.assertTrue(screen_l<projected<screen_r)
                for p in phases:
                    for x,y,yaw in p["routes"][robot]:
                        dx,dy = x-xy[0],y-xy[1]
                        n = max(1,math.ceil(math.hypot(dx,dy)/.04))
                        for j in range(n+1):
                            point = [xy[0]+dx*j/n,xy[1]+dy*j/n]
                            # Footprint circumscribed radius ~.20; allow an
                            # extra ~.12 clearance for control/tracking.
                            for left,bottom,right,top,owner,name in obstacles:
                                distance = math.hypot(max(0,left-point[0],point[0]-right),
                                                      max(0,bottom-point[1],point[1]-top))
                                self.assertGreater(distance,.32,(robot,p["id"],point,owner,name))
                            self.assertGreater(abs(point[0]),.44)  # disjoint half-corridors
                        xy = [x,y]
                    if p["kind"] == "rendezvous":
                        seen_holds.add(p["id"])
                        # Both cameras aim at the actual same gallery sign and
                        # it fits the central portion of each camera image.
                        self.assertAlmostEqual(yaw,math.pi/2)
                        self.assertLess(abs(math.atan2(-x,5.76-y)),math.radians(20))
            self.assertEqual(len(seen_holds),2)

    def test_reject_unknown_treatment(self):
        with tempfile.TemporaryDirectory() as temp:
            for scenario,factor in [("bogus","distinct"),("benchmark","random"),("lab","identical")]:
                with self.assertRaises(ValueError):
                    build(Path(temp),scenario=scenario,appearance=factor)

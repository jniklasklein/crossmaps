"""Geometric checks against the *generated SDF*, not a second waypoint map."""
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from urllib.parse import unquote, urlparse
import xml.etree.ElementTree as ET

from generate_world import build


def pose(element):
    return list(map(float,element.findtext("pose","0 0 0 0 0 0").split()))


def boxes(world):
    """Conservative world AABBs for traversable-height/visibility assertions."""
    for model in world.findall("model"):
        if model.findtext("static") != "true":
            continue
        ox,oy,oz,roll,pitch,yaw=pose(model)
        assert (roll,pitch,yaw)==(0,0,0)
        for col in model.findall("link/collision"):
            x,y,z,roll,pitch,yaw=pose(col)
            shape=col.find("geometry")[0]
            if shape.tag=="box":
                assert (roll,pitch,yaw)==(0,0,0)
                sx,sy,sz=map(float,shape.findtext("size").split())
            else:
                assert shape.tag=="cylinder" and (roll,pitch,yaw)==(0,0,0)
                sx=sy=2*float(shape.findtext("radius")); sz=float(shape.findtext("length"))
            yield (model.get("name"),col.get("name"),
                   (x+ox-sx/2,y+oy-sy/2,z+oz-sz/2),(x+ox+sx/2,y+oy+sy/2,z+oz+sz/2))


def samples(a,b,step=.04):
    n=max(1,math.ceil(math.dist(a,b)/step))
    for i in range(n+1):
        yield tuple(x+(y-x)*i/n for x,y in zip(a,b))


class MazeWorldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.temp.cleanup)
        cls.sdf=build(Path(cls.temp.name),scenario="maze")
        cls.world=ET.parse(cls.sdf).getroot().find("world")
        cls.scene=json.loads(cls.sdf.with_name("scene.json").read_text())
        cls.plan=cls.scene["benchmark"]
        cls.obstacles=list(boxes(cls.world))

    def test_deterministic_protocol_assets_and_true_distinct_spawns(self):
        plan=self.plan
        self.assertEqual(plan["id"],"rendezvous_maze_v1")
        self.assertEqual(plan["phases"][0]["kind"],"separate_start")
        self.assertEqual(hashlib.sha256(json.dumps(plan["phases"],sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                         plan["route_sha256"])
        old=self.sdf.read_bytes()
        self.assertEqual(build(Path(self.temp.name),scenario="maze").read_bytes(),old)
        for node in self.world.findall(".//mesh/uri"):
            self.assertTrue(Path(unquote(urlparse(node.text).path)).is_file())
        for robot,p in plan["spawns"].items():
            spawned=pose(self.world.find(f"model[@name='{robot}']"))
            self.assertEqual([spawned[0],spawned[1],spawned[5]],p)
            self.assertEqual(plan["phases"][0]["routes"][robot],[p])
        a,b=plan["spawns"].values()
        self.assertGreater(math.dist(a[:2],b[:2]),9)
        # Each start looks into a different structure in the depth range of
        # its real, low camera. Across a 50° cone every ray hits geometry in
        # the rover's own wing rather than a common distant wall.
        target={"rover_a":"south_archive_counter","rover_b":"east_dispatch_dock"}
        for robot,(x,y,yaw) in plan["spawns"].items():
            for d in range(-25,26,5):
                direction=yaw+math.radians(d)
                hit=None
                for s in samples((x,y),(x+8*math.cos(direction),y+8*math.sin(direction)),.025):
                    hit=next((m for m,_,lo,hi in self.obstacles
                              if lo[0]<=s[0]<=hi[0] and lo[1]<=s[1]<=hi[1] and lo[2]<=.103<=hi[2]),None)
                    if hit:
                        break
                self.assertTrue(hit,(robot,d))
                if d==0:
                    self.assertEqual(hit,target[robot])
                self.assertGreater(s[0]*(1 if robot=="rover_b" else -1),3.)

    def check_route_clearance(self, plan, lane_edge):
        for robot,start in plan["spawns"].items():
            p=start[:2]; length=0; headings=[]
            for phase in plan["phases"]:
                for x,y,yaw in phase["routes"][robot]:
                    distance=math.dist(p,(x,y)); length+=distance
                    if distance>0:
                        headings.append(math.atan2(y-p[1],x-p[0]))
                    for q in samples(p,(x,y)):
                        # The bound on x applies even if one rover is late,
                        # stationary, or turning at a corner.
                        self.assertGreaterEqual(q[0]*(1 if robot=="rover_b" else -1),lane_edge-1e-8)
                        for model,name,lo,hi in self.obstacles:
                            if hi[2]<.02 or lo[2]>.40:
                                continue
                            clear=math.hypot(max(lo[0]-q[0],q[0]-hi[0],0),
                                             max(lo[1]-q[1],q[1]-hi[1],0))
                            self.assertGreater(clear,.36,(robot,phase["id"],q,model,name))
                    p=(x,y)
            self.assertTrue(26<length<33)
            turns=[(b-a+math.pi)%math.tau-math.pi for a,b in zip(headings,headings[1:])]
            for sign in (1,-1):
                self.assertGreaterEqual(sum(abs(t-sign*math.pi/2)<.02 for t in turns),3)

    def test_all_legs_have_rover_clearance_at_arbitrary_progress(self):
        self.check_route_clearance(self.plan, .60)

    def test_parallel_control_changes_dwell_geometry_without_changing_the_world(self):
        from benchmark_route import POS_TOL, wrap
        with tempfile.TemporaryDirectory() as tmp:
            sdf=build(Path(tmp),scenario="maze",maze_route="parallel-view")
            scene=json.loads(sdf.with_name("scene.json").read_text())
            parallel=scene["benchmark"]
        self.assertEqual(parallel["spawns"],self.plan["spawns"])
        self.assertEqual(parallel["landmarks"],self.plan["landmarks"])
        self.assertNotEqual(parallel["route_sha256"],self.plan["route_sha256"])
        self.assertEqual(parallel["route_variant"],"parallel-view")
        self.check_route_clearance(parallel, .34)
        # Two circumscribed 0.19 m rover bodies plus both arrival tolerances.
        self.assertGreater(.68-2*POS_TOL,2*.19)
        for i, (old, phase) in enumerate(zip(self.plan["phases"],parallel["phases"])):
            self.assertEqual({k:v for k,v in old.items() if k!="routes"},
                             {k:v for k,v in phase.items() if k!="routes"})
            if phase["kind"]!="rendezvous":
                if not phase.get("opportunity"):
                    self.assertEqual(phase["routes"],old["routes"])
                continue
            approach=parallel['phases'][i-1]
            target=parallel["landmarks"][phase["place_id"]]["target_xyz"]
            for stop in (approach,phase):
                a,b=[pts[-1] for pts in stop["routes"].values()]
                self.assertAlmostEqual(math.dist(a[:2],b[:2]),.68)
                self.assertAlmostEqual(wrap(a[2]-b[2]),0.)
                for p in (a,b):
                    # Both see the physical landmark in the central portion
                    # of the cameras' ~70° horizontal FOV.
                    self.assertLess(abs(wrap(math.atan2(target[1]-p[1],target[0]-p[0])-p[2])),math.radians(16))
                    for q in samples((*p[:2],.103),target):
                        self.assertFalse(any(m!=phase["place_id"] and all(l<=v<=h for l,v,h in zip(lo,q,hi))
                                             for m,_,lo,hi in self.obstacles),(phase["id"],q))
            for robot in phase["routes"]:
                self.assertAlmostEqual(math.dist(approach["routes"][robot][-1][:2],phase["routes"][robot][-1][:2]),.43)
        self.check_controller(parallel,.50)

    def test_three_distinct_reserved_rendezvous_have_shared_camera_sightlines(self):
        points=[]
        for phase in self.plan["phases"]:
            if phase["kind"]!="rendezvous":
                continue
            site=phase["place_id"]
            target=self.plan["landmarks"][site]["target_xyz"]
            points.append(target[:2])
            self.assertIsNotNone(self.world.find(f"model[@name='{site}']"))
            for (p,) in phase["routes"].values():
                distance=math.dist(target[:2],p[:2])
                self.assertTrue(1.8<distance<3.)
                self.assertAlmostEqual(math.atan2(target[1]-p[1],target[0]-p[0]),p[2])
                for q in samples((*p[:2],.103),target):
                    self.assertFalse(any(m!=site and all(l<=v<=h for l,v,h in zip(lo,q,hi))
                                         for m,_,lo,hi in self.obstacles), (site,q))
        self.assertEqual(len(points),3)
        for i,a in enumerate(points):
            for b in points[i+1:]:
                self.assertGreater(math.dist(a,b),4.)

    def test_reject_twin_appearance_overrides(self):
        with self.assertRaises(ValueError):
            build(Path(self.temp.name),scenario="maze",appearance="identical")

    def test_camera_motion_opportunity_is_real_and_not_counted_as_another_rendezvous(self):
        from maze_world import itinerary
        main = [p for p in self.plan["phases"] if p["kind"] == "rendezvous"]
        original = itinerary("single-view")
        self.assertEqual(hashlib.sha256(json.dumps(original,sort_keys=True,separators=(",",":")).encode()).hexdigest(),
                         "5a3297db66b438ab06126f6e6295cd398f2fbd0b95adc5789b0e4c05e0341daf")
        self.assertEqual([p for p in self.plan["phases"] if "opportunity" not in p],original)
        for stop in main:
            approach = self.plan["phases"][self.plan["phases"].index(stop)-1]
            self.assertEqual((approach["kind"],approach["opportunity"]),("transit","unscored_shared_approach"))
            self.assertNotIn("place_id",approach)
            self.assertEqual((approach["dwell_s"],stop["dwell_s"]),(14,30))
            for robot in stop["routes"]:
                a, b = approach["routes"][robot][-1],stop["routes"][robot][-1]
                self.assertAlmostEqual(math.dist(a[:2], b[:2]),.43)
                self.assertAlmostEqual(math.atan2(b[1]-a[1], b[0]-a[0]),b[2])
                self.assertEqual(a[2],b[2])

    def test_furnishing_arms_do_not_change_the_driving_route(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=build(Path(tmp),scenario="maze",maze_furnishings="original",maze_route="two-view")
            original=json.loads(path.with_name("scene.json").read_text())["benchmark"]
            self.assertEqual(original["route_sha256"],self.plan["route_sha256"])
            self.assertEqual(original["furnishings"],"original")
            self.assertEqual(self.plan["furnishings"],"detailed")
            self.assertIsNone(ET.parse(path).find(".//visual[@name='returns_table_top']"))

    def test_every_gallery_has_distinguishable_props_in_both_cameras_at_both_distances(self):
        # Project actual rendered-object centers at the recorded calibration;
        # checking a landmark's nominal center alone misses top-shelf objects
        # outside a rover camera's narrow vertical FOV. This is not a score for
        # visual feature repeatability or object identity.
        props={"reading_nook":("atlas_paper","lamp_shade","returns_table_side_0"),
               "pump_gallery":("chest_latch_0","drive_hub","valve_stem"),
               "tile_atrium":("terracotta_0","can_handle_1","watering_rose")}
        for site,names in props.items():
            group=self.world.find(f"model[@name='{site}']")
            origin=pose(group)[:3]
            targets=[tuple(a+b for a,b in zip(origin,pose(group.find(f"link/visual[@name='{name}']"))))
                     for name in names]
            phases=[p for p in self.plan["phases"] if p["id"] in (site,site+"_approach")]
            self.assertEqual(len(phases),2)
            for phase in phases:
                for robot,points in phase["routes"].items():
                    x,y,heading=points[-1]
                    calib=self.scene["robots"][robot]
                    fx,_,cx=calib["K_640x360"][0]
                    _,fy,cy=calib["K_640x360"][1]
                    ox,oy,oz=calib["camera_optical"]["translation"]
                    cs,sn=math.cos(heading),math.sin(heading)
                    x+=ox*cs-oy*sn; y+=ox*sn+oy*cs
                    us,vs=[],[]
                    for px,py,pz in targets:
                        dx,dy=px-x,py-y
                        depth=cs*dx+sn*dy
                        self.assertTrue(.1<depth<8)
                        u=(cx+fx*(sn*dx-cs*dy)/depth)/640
                        v=(cy-fy*(pz-oz)/depth)/360
                        self.assertTrue(.07<u<.93 and .07<v<.93,(site,robot,u,v))
                        us.append(u);vs.append(v)
                    self.assertGreater(max(us)-min(us),.34)
                    self.assertGreater(max(vs)-min(vs),.10)

    def test_route_finishes_and_parks_with_the_real_controller_and_ideal_kinematics(self):
        self.check_controller(self.plan, 1.15)

    def check_controller(self, plan, min_separation):
        # Tests the ordering, time limits and finite controls; not a substitute
        # for a skid-steer Gazebo run or an alignment accuracy score.
        from benchmark_route import Route, STOP, wrap
        controller=Route(plan,"maze_kinematic_check")
        poses={k:tuple(p) for k,p in plan["spawns"].items()}
        for step in range(6000):
            t=step*.1
            commands=controller.step(step*100000000,poses,t)
            if controller.data["status"]=="completed":
                break
            for k,(v,w) in commands.items():
                x,y,yaw=poses[k]
                poses[k]=(x+.1*v*math.cos(yaw),y+.1*v*math.sin(yaw),wrap(yaw+.1*w))
            self.assertGreater(math.dist(poses["rover_a"][:2],poses["rover_b"][:2]),min_separation)
        self.assertEqual(controller.data["status"],"completed")
        self.assertTrue(all(v==STOP for v in commands.values()))
        self.assertEqual([w["id"] for w in controller.data["windows"] if w.get("completed")],
                         [p["id"] for p in plan["phases"]])


if __name__=="__main__":
    unittest.main()

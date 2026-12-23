import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from simulation.gazebo.probes.record_warp_clip import ROUTE_STARTS, STARTS, command, prepare
from simulation.gazebo.probes.score_warp_geometry import metrics


class WarpClipTest(unittest.TestCase):
    def test_scoring_counts_abstention_as_miss(self):
        counts=np.zeros((4,4),int)
        # Void padding is row/column 0, generic structure row/column 1,
        # GT instance 1 row/column 2. An abstention and an FP both matter.
        counts[2,0]=2; counts[2,2]=4; counts[1,2]=1
        s=metrics(counts,[1])
        self.assertAlmostEqual(s['precision'],4/5)
        self.assertAlmostEqual(s['recall'],4/6)
        self.assertAlmostEqual(s['IoU'],4/7)

    def test_micro_route_keeps_rovers_separate_and_turns_back(self):
        samples=[i/100 for i in range(1200)]
        for r in STARTS:
            cmds=[command(r,t) for t in samples]
            self.assertAlmostEqual(sum(v for v,_ in cmds)/100,.48)
            self.assertAlmostEqual(sum(w for _,w in cmds)/100,0.)
            self.assertGreater(max(abs(w) for _,w in cmds),.2)
            self.assertEqual(cmds[0],(0.,0.))
            self.assertEqual(cmds[-1],(0.,0.))
        self.assertNotEqual(command('rover_a',5)[1],command('rover_b',5)[1])
        with self.assertRaises(ValueError): command('invalid',0.)

    def test_prepare_preserves_original_and_moves_only_rovers(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); orig=root/'a.sdf'; dest=root/'b.sdf'
            text='<sdf><world><model name="maze_architecture"><pose>0 0 0 0 0 0</pose><uri>assets/box.dae</uri></model>'+''.join(
                f'<model name="{r}"><pose>9 9 0 0 0 0</pose></model>' for r in STARTS)+'</world></sdf>'
            orig.write_text(text)
            prepare(orig,dest)
            parsed=ET.parse(dest)
            self.assertEqual(orig.read_text(),text)
            self.assertEqual(parsed.findtext('.//model[@name="maze_architecture"]/pose'),'0 0 0 0 0 0')
            self.assertEqual(parsed.findtext('.//uri'),(root/'assets/box.dae').resolve().as_uri())
            for r,(x,y,yaw) in STARTS.items():
                self.assertEqual(list(map(float,parsed.findtext(f'.//model[@name="{r}"]/pose').split())),
                                 [x,y,.002,0,0,yaw])
            orig.write_text('<sdf><world/></sdf>')
            with self.assertRaises(ValueError): prepare(orig,dest)

    def test_revision_routes_are_distinct_bounded_and_stop(self):
        times=np.linspace(0,8,160)
        profiles=('redesign-approach','redesign-oblique')
        for r in STARTS:
            self.assertNotEqual(ROUTE_STARTS[profiles[0]][r],ROUTE_STARTS[profiles[1]][r])
            series=[[command(r,t,p) for t in times] for p in profiles]
            self.assertNotEqual(*series)
            for trace in series:
                self.assertEqual(trace[0],(0.,0.))
                self.assertEqual(trace[-1],(0.,0.))
                self.assertTrue(all(0 <= v <= .16 and abs(w)<=.4 for v,w in trace))
        with self.assertRaises(ValueError): command('rover_a',0,'unknown')

    def test_office_revisit_is_a_separate_world_and_stops(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'lab.sdf';out=Path(d)/'prepared.sdf'
            path.write_text('<sdf><world><model name="room_architecture"/>'+''.join(
                f'<model name="{r}"><pose>0 0 0 0 0 0</pose></model>' for r in STARTS)+'</world></sdf>')
            with self.assertRaises(ValueError):prepare(path,out)
            prepare(path,out,ROUTE_STARTS['office-revisit'],layout='office')
            for r in STARTS:
                self.assertEqual(command(r,12,'office-revisit'),(0.,0.))
                self.assertLess(command(r,4,'office-revisit')[1]*command(r,8,'office-revisit')[1],0.)


if __name__=='__main__': unittest.main()

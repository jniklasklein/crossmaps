"""Analytic optical-camera checks independent of estimator and Gazebo APIs."""
import tempfile
import unittest
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from object_truth import BACKGROUND, UNKNOWN, ObjectTruth, instance_key, office_instance_key
from maze_world import build_maze


class ObjectTruthTests(unittest.TestCase):
    @staticmethod
    def two_surfaces():
        # Front plate at z=2 partly occludes a background wall at z=4.
        def plane(x,y,z):
            points=np.array([[-x,-y,z],[-x,y,z],[x,y,z],[x,-y,z]])
            return points[[[0,1,2],[0,2,3]]]
        return ObjectTruth(np.concatenate([plane(10,10,4),plane(.6,.6,2)]),
                           [0,0,1,1],{1:'plate'})

    def test_nearest_surface_and_missing_depth(self):
        camera=np.array([[4,0,2],[0,4,2],[0,0,1]])
        depth=np.full((5,5),4.)
        depth[1:4,1:4]=2.
        depth[1,1]=4.     # bad alignment / depth sees *behind* front plate
        depth[1,3]=1.30   # dynamic intruder in front of the plate
        depth[3,2]=np.nan
        depth[3,3]=np.inf
        depth[0,1]=0.
        scene=self.two_surfaces()
        expected=np.zeros_like(depth,int)
        expected[1:4,1:4]=1
        for y,x in [(1,1),(1,3),(3,2),(3,3),(0,1)]:
            expected[y,x]=UNKNOWN
        np.testing.assert_array_equal(scene.label(depth,camera,np.eye(4)),expected)
        np.testing.assert_array_equal(scene.label(depth,camera,np.eye(4),stride=2),expected[::2,::2])

    def test_perspective_and_clipping(self):
        # Triangle plane z - 0.8*x = 1; one corner is behind the camera.
        # Interpolating z directly in screen space would fail.
        tri=np.array([[[-2,-2,-.6],[4,-2,4.2],[0,3,1.]]])
        scene=ObjectTruth(tri,[4],{4:'ramp'})
        K=np.array([[8,0,2],[0,8,2],[0,0,1]])
        xx=np.indices((5,5))[1]
        expected_z=1/(1-.8*(xx-2)/8)
        np.testing.assert_array_equal(scene.label(expected_z,K,np.eye(4)),np.full((5,5),4))

    def test_empty_view_and_pose_direction(self):
        scene=self.two_surfaces()
        T=np.eye(4)
        T[:3,3]=[0,0,3]
        K=np.array([[2,0,1],[0,2,1],[0,0,1]])
        np.testing.assert_array_equal(scene.label(np.ones((3,3)),K,T),np.zeros((3,3)))
        T[:3,3]=[0,0,5]
        np.testing.assert_array_equal(scene.label(np.ones((3,3)),K,T),np.full((3,3),UNKNOWN))
        T[0,0]=-1
        with self.assertRaises(ValueError):
            scene.label(np.ones((3,3)),K,T)

    def test_semantic_groups(self):
        self.assertEqual(instance_key('reading_nook','lamp_elbow'),instance_key('reading_nook','lamp_shade'))
        self.assertEqual(instance_key('east_dispatch_dock','case_2'),instance_key('east_dispatch_dock','strap_2_-1'))
        self.assertNotEqual(instance_key('east_dispatch_dock','case_2'),instance_key('east_dispatch_dock','strap_1_-1'))
        self.assertEqual(instance_key('reading_nook','binding_0_4'),instance_key('reading_nook','foil_0_4'))
        self.assertNotEqual(instance_key('reading_nook','binding_0_4'),instance_key('reading_nook','binding_0_5'))
        self.assertEqual(instance_key('reading_nook','unknown_part'),UNKNOWN)
        self.assertEqual(instance_key('maze_architecture','parquet'),BACKGROUND)

    def test_generated_detailed_sdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=ET.Element('sdf')
            world=ET.SubElement(root,'world',name='crossmaps_lab')
            build_maze(world,Path(tmp)/'assets',{})
            path=Path(tmp)/'world.sdf'
            ET.ElementTree(root).write(path)
            scene=ObjectTruth.from_sdf(path)
            for model in world.findall('model'):
                for v in model.findall('link/visual'):
                    self.assertNotEqual(instance_key(model.get('name'),v.get('name')),UNKNOWN,v.get('name'))
            self.assertEqual(len(scene.instances),55)
            self.assertIn('tile_atrium/watering_can',scene.instances.values())
            self.assertIn(UNKNOWN,scene.ids) # alpha-masked geometry is never called a true positive
            # Keep the insulation one-way: no evaluator read of estimator output.
            self.assertEqual(set(scene.instances),set(range(1,56)))

    def test_office_physical_instances_do_not_group_neighbors_via_furniture_model(self):
        office=office_instance_key
        self.assertNotEqual(office('recycling_bins','bin0'),office('recycling_bins','bin1'))
        self.assertEqual(office('workbench','monitor_neck'),office('workbench','screen'))
        self.assertNotEqual(office('workbench','screen'),office('workbench','desktop'))
        self.assertEqual(office('oak_bookshelf','book_2_0_pages'),office('oak_bookshelf','book_2_0_cover1'))
        self.assertNotEqual(office('oak_bookshelf','book_2_0_spine'),office('oak_bookshelf','book_2_1_spine'))
        self.assertEqual(office('room_architecture','right_skirting',True),office('room_architecture','right_wall',True))
        self.assertEqual(office('room_architecture','right_wall'),BACKGROUND)
        self.assertEqual(office('unexpected','bin0'),UNKNOWN)
        with tempfile.TemporaryDirectory() as tmp:
            from scene_geometry import build_room
            root=ET.Element('sdf');world=ET.SubElement(root,'world',name='crossmaps_lab')
            build_room(world,Path(tmp)/'assets',{})
            path=Path(tmp)/'lab.sdf';ET.ElementTree(root).write(path)
            with self.assertRaises(ValueError):ObjectTruth.from_sdf(path)
            labels=ObjectTruth.from_sdf(path,layout='office',physical_surfaces=True)
            self.assertIn('office/keyboard',labels.instances.values())
            self.assertIn('architecture/floor/oak',labels.instances.values())
            self.assertIn(UNKNOWN,labels.ids)  # transparent foliage remains unscorable


if __name__=='__main__':
    unittest.main()

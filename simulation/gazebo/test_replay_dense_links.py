"""Geometry-only fixtures: different observations, distinct viewpoints, and overlap ambiguity."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_dense_links import Observation, _assign, _edge, _overlaps, match_tracks, observations, similarity


def obj(robot,fid,x=0.,pose_x=0.,sid='1'):
    xx,yy=np.meshgrid(np.linspace(-.08,.08,6),np.linspace(-.08,.08,6))
    xyz=np.column_stack([x+xx.ravel(),yy.ravel(),yy.ravel()*0+1]).astype(np.float32)
    hist=np.zeros(864,np.float32);hist[20]=1
    return Observation(robot,robot+'-session',fid,sid,xyz,np.median(xyz,axis=0),
                       xyz.min(0),xyz.max(0),.22,np.array([60,120,130]),
                       hist,np.array([pose_x,0,0]),np.array([0,0,1]),1.,.95,0.,np.arange(40))


class TestDenseLinks(unittest.TestCase):
    def test_corroboration_and_one_to_one(self):
        a=[obj('rover_a','a0'),obj('rover_a','a1',pose_x=.13)]
        b=[obj('rover_b','b0'),obj('rover_b','b1',pose_x=.15)]
        p=match_tracks([a,b])
        self.assertEqual([v['state'] for v in p],['confirmed'])
        self.assertEqual(len(p[0]['members'][0]['witnesses']),2)
        p=match_tracks([a[:1],b[:1]])
        self.assertEqual([v['state'] for v in p],['provisional'])
        a[1].origin=a[0].origin.copy();b[1].origin=b[0].origin.copy()
        self.assertEqual(_edge(a,b)[2],0.)
        self.assertEqual(_assign(np.array([[.9,.97],[.86,.1]]),.5),[(0,1),(1,0)])

    def test_same_colour_neighbor_is_not_evidence(self):
        a=obj('rover_a','a');b=obj('rover_b','b',x=.5)
        self.assertEqual(similarity(a,b,True),0.)
        left=[obj('a','one'),obj('a','two')]
        right=[obj('a','one'),obj('a','two')]
        self.assertTrue(_overlaps(left,right))
        for ob in right:ob.mask+=50
        self.assertFalse(_overlaps(left,right))

    def test_mask_registration_and_invalid_depth(self):
        f=dict(depth=np.full((120,160),np.nan,np.float32),K=np.eye(3),rgb=np.zeros((120,160,3),'uint8'),
               robot_id='a',id='frame',session_id='s')
        m=np.ones((1,30,40),bool)
        self.assertEqual(observations(f,np.eye(4),m),[])
        with self.assertRaises(ValueError):observations(f,np.eye(4),m[:,:,:-1])


if __name__=='__main__':unittest.main()

import sys
import unittest
from collections import Counter
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).parent/'probes'))
from score_rendezvous_registration import (CAN,CRATE,terminal_backend,first_anchored_pose,
                                          pose_comparison,targets_and_duplicates)
from collab_backend import Backend
from score_entities import uid


def pose(x):
    t=np.eye(4);t[0,3]=x
    return t


class RendezvousScore(unittest.TestCase):
    def test_matched_relative_and_first_anchor_are_invariant_to_gauge_not_robot_error(self):
        gt={'a':pose(1.),'b':pose(2.),'b2':pose(2.5)}
        before={'a':pose(11.),'b':pose(12.2),'b2':pose(12.7)}
        after={k:pose(3.)@p for k,p in gt.items()}
        r=pose_comparison([('a','b'),('a','b2')],before,after,gt)
        self.assertAlmostEqual(r['off']['translation_rmse_m'],.2)
        self.assertAlmostEqual(r['on']['translation_rmse_m'],0.)
        a=first_anchored_pose(before,gt,'a',{'a':'robot_A','b':'robot_B','b2':'robot_B'})
        self.assertAlmostEqual(a['robot_B']['translation_rmse_m'],.2)
        self.assertEqual(a['whole_route']['poses'],3)

    def test_frozen_origins_partial_packet_and_postterminal_factors(self):
        b=Backend();b.robots={'A':'s'};b.reference_session='s'
        b.sessions={'s':dict(keyframe_ids=['x','y','parked'],submap_ids=['sub'])}
        b.submaps={'sub':dict(keyframe_ids=['x','y','parked'],aligned=True,T_local_submap=pose(0),
                              T_world_submap=pose(9),points=np.ones((1,3))*99)}
        b.constraints={'after':dict(kind='loop',source='sub',target='sub',source_frame='parked',target_frame='x')}
        frames=[dict(id=k,submap_id='sub',T_local_camera=pose(i),T_submap_camera=pose(9),
                     points_camera=np.zeros((1,3)),colors=np.zeros((1,3),np.uint8)) for i,k in enumerate(('x','y'))]
        with self.assertRaisesRegex(ValueError,'Post-terminal loop evidence'):
            terminal_backend(b,frames,{})
        b.constraints.clear()  # parked captures without a loop can be trimmed exactly
        model=terminal_backend(b,frames,{})
        self.assertEqual(model.sessions['s']['keyframe_ids'],['x','y'])
        self.assertFalse(model.constraints);self.assertFalse(model.entity_links)
        self.assertLess(model.submaps['sub']['points'].max(),2)
        model.submaps['sub']['T_local_submap'][0,3]=55
        self.assertEqual(b.submaps['sub']['T_local_submap'][0,3],0)
        self.assertEqual(frames[0]['T_submap_camera'][0,3],9)
        with self.assertRaises(ValueError):terminal_backend(b,frames[1:],{})

    def test_named_recovery_counts_unique_ids_and_reports_unclassified_neighbor_spill(self):
        p='tile_atrium/terracotta_0'; rows=[];point={};groups=[];edges=[];res=[]
        for i in (1,2):
            ms=[]
            for robot in ('a','b'):
                sid=str(i); f=robot+sid;e=uid('entity',robot,'s',sid)
                rows.append(dict(frame=f,robot=robot,session='s',raw_eid=sid,raw_sid=sid))
                point[f,sid]=(Counter({CRATE:86,p:14}),100)
                ms.append(dict(id=e,robot_id=robot,local_id=sid))
            groups.append(dict(id='g'+sid,members=ms));edges.append(dict(id=sid,members=[m['id'] for m in ms]))
            res.append(dict(link=sid,outcome='correct',truth=[CRATE,CRATE]))
        out,_=targets_and_duplicates(dict(link_results=res,shared_visible_names=[p,CRATE,CAN]),
            dict(global_entities=groups,entity_links=edges),dict(mixed=[]),[p],dict(point_votes=point,rows=rows),{})
        self.assertEqual(out['excess_confirmed_ids'],1)
        self.assertEqual(len(out['targets'][p]['all_confirmed_group_votes']),2)
        self.assertFalse(out['targets'][p]['correct'])

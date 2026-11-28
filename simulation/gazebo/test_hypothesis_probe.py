from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent/'probes'))
from hypothesis_probe import select_edges


def pose(x):
    T=np.eye(4)
    T[0,3]=x
    return T


def graph(candidates):
    """Triples: A position, B position, hypothesis for B's raw origin in A."""
    frames, edges={},{}
    for i,(a,b,offset) in enumerate(candidates):
        ai,bi=f'a{i}',f'b{i}'
        for key,robot,x in ((ai,'A',a),(bi,'B',b)):
            frames[key]=dict(robot_id=robot,source_id=robot+'s',stamp_ns=i,T_local_camera=pose(x))
        e=dict(kind='loop',target_frame=ai,source_frame=bi,
               T_targetcamera_sourcecamera=pose(offset+b-a))
        edges[str(i)]=e
    return SimpleNamespace(keyframes=frames,constraints=edges)


class HypothesisProbeTests(unittest.TestCase):
    def test_parallax_required_on_both_sides(self):
        for pairs in ([(0,0,9),(1,0,9)], [(0,0,9),(.449,1,9)], [(0,0,9)]*6):
            self.assertEqual(select_edges(graph(pairs))['ids'],[])
        self.assertEqual(select_edges(graph([(0,0,9),(.45,.45,9)]))['ids'],['0','1'])

    def test_two_equal_but_contradictory_alignments_abstain(self):
        g=graph([(0,0,9),(1,1,9),(2,2,0),(3,3,0)])
        self.assertEqual(select_edges(g)['reason'],'tied_incompatible_hypotheses')
        self.assertEqual(select_edges(g,eligible_ids=['0','1'])['ids'],['0','1'])

    def test_order_direction_and_active_state_not_evidence(self):
        g=graph([(0,0,9),(1,1,9),(2,2,9),(3,3,0),(4,4,0)])
        result=select_edges(g)
        self.assertEqual(result['ids'],['0','1','2'])
        g.constraints=dict(reversed(list(g.constraints.items())))
        for e in g.constraints.values():
            e['source_frame'],e['target_frame']=e['target_frame'],e['source_frame']
            e['T_targetcamera_sourcecamera']=np.linalg.inv(e['T_targetcamera_sourcecamera'])
            e.update(active=True,state='conflicting')
        self.assertEqual(select_edges(g),result)

    def test_drift_tolerance_increases_but_is_capped(self):
        for travel,offset,accepted in ((1,.39,False),(2,.5,True),(20,1.26,False)):
            g=graph([(0,0,0),(travel,travel,offset)])
            self.assertEqual(bool(select_edges(g)['ids']),accepted)

    def test_do_not_combine_sessions_or_nonloops(self):
        g=graph([(0,0,9),(1,1,9)])
        g.keyframes['b1']['source_id']='new_odom_origin'
        self.assertEqual(select_edges(g)['reason'],'multiple_session_pairs')
        g.constraints['1']['kind']='anchor'
        self.assertEqual(select_edges(g)['reason'],'insufficient_independent_evidence')

"""Controlled absence/return opportunity; no truth claims from a planned route."""
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from collections import Counter
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from score_atrium_revisit import PHASES, TARGETS, choose_opportunity, outside, shared_retention, run as grade
from score_scene_graph import node_names
from benchmark_route import Route, validate_plan, wrap
from generate_world import build
from test_maze_world import boxes, samples


class Revisit(unittest.TestCase):
    def test_exact_parallel_prefix_and_revisit_pose_clearance_in_original_world(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=build(Path(tmp),scenario='maze',maze_route='atrium-revisit')
            sdf=p.read_bytes().decode()
            plan=json.loads(p.with_name('scene.json').read_bytes())['benchmark']
            fixed=build(Path(tmp),scenario='maze',maze_route='parallel-view')
            baseline=json.loads(fixed.with_name('scene.json').read_bytes())['benchmark']
            self.assertEqual(fixed.read_bytes().decode(),sdf)
            self.assertEqual(plan['phases'][:-3],baseline['phases'])
            self.assertNotEqual(plan['route_sha256'],baseline['route_sha256'])
            self.assertEqual([p['id'] for p in plan['phases'][-4:]],list(PHASES))
            actual=validate_plan(plan)['phases'][-4:]
            self.assertEqual(actual[0]['place_id'],actual[-1]['place_id'])
            self.assertTrue(all(p['kind']=='transit' and 'place_id' not in p for p in actual[1:3]))
            obstacles=list(boxes(ET.fromstring(sdf).find('world')))
        # Full path of the extra segment, not just the four poses or a 2-D sketch.
        for r,sign in [('rover_a',-1),('rover_b',1)]:
            stops=[p['routes'][r][0] for p in actual]
            self.assertGreater(math.dist(stops[1][:2],stops[2][:2]),.70)
            self.assertGreater(math.dist(stops[0][:2],stops[3][:2]),.24)
            for a,b in zip(stops,stops[1:]):
                for x,y in samples(a[:2],b[:2]):
                    self.assertGreaterEqual(x*sign,.34)
                    for m,n,lo,hi in obstacles:
                        if hi[2] < .02 or lo[2] > .4:continue
                        self.assertGreater(math.hypot(max(lo[0]-x,x-hi[0],0),max(lo[1]-y,y-hi[1],0)),.36,(r,m,n))
        poses={r:p[0] for r,p in actual[0]['routes'].items()}
        route=Route(dict(id=plan['id'],phases=actual),'test')
        for i in range(2600):
            motions=route.step(i*100_000_000,poses,i*.1)
            for r,(v,w) in motions.items():
                x,y,yaw=poses[r]
                poses[r]=(x+v*math.cos(yaw)*.1,y+v*math.sin(yaw)*.1,wrap(yaw+w*.1))
            self.assertGreater(math.dist(poses['rover_a'][:2],poses['rover_b'][:2]),.49)
            if route.data['status']=='completed':break
        self.assertEqual([w['id'] for w in route.data['windows'] if w['completed']],list(PHASES))

    def test_absence_cannot_be_inferred_from_no_labels_or_a_single_parked_capture(self):
        windows=[dict(start_ns=x*10**9,end_ns=(x+5)*10**9) for x in (0,6,12,18)]
        captures=[dict(id=str(t),stamp_ns=t*10**9,rgb_stamp_ns=t*10**9) for t in (1,2,7,13,19,20)]
        vis={f['id']:({'can'} if f['id'] in ('1','2','19','20') else set()) for f in captures}
        case=lambda cb,frames=captures:choose_opportunity('can',windows,frames,vis,cb)
        self.assertFalse(case(lambda f,t:False)['qualified'])  # unmodeled depth is not absence
        self.assertFalse(case(lambda f,t:f['id']=='7')['qualified'])
        duplicate=[dict(f,rgb_stamp_ns=7*10**9) if f['id']=='13' else f for f in captures]
        self.assertFalse(case(lambda f,t:True,duplicate)['qualified'])
        yes=case(lambda f,t:True)
        self.assertEqual((yes['before'],yes['away'],yes['after']),('2',['7','13'],'19'))

    def test_full_box_must_be_outside_not_only_center_or_some_corners(self):
        K=np.array([[20,0,10],[0,20,10],[0,0,1]])
        xyz=np.array([[0.,0.,1.],[1.,0.,1.]])
        self.assertFalse(outside(xyz,np.eye(4),K,(20,20)))
        self.assertTrue(outside(xyz+[3,0,0],np.eye(4),K,(20,20)))
        self.assertTrue(outside(xyz-[0,0,2],np.eye(4),K,(20,20)))

    def test_qualified_but_unlinked_is_distinct_from_no_recorded_visibility_gap(self):
        first=TARGETS[0]
        model=SimpleNamespace(instances=dict(enumerate(TARGETS,1)),ids=np.arange(1,6),
            triangles=np.repeat(np.array([[[-.1,0,1.],[0,0,1.],[0,.1,1.]]]),5,axis=0))
        windows=[dict(id=p,start_ns=t*10**9,end_ns=(t+4)*10**9,completed=True) for p,t in zip(PHASES,(0,6,12,18))]
        truth={}; frames=[]; samples={}; vis={'a':{},'b':{}}; local={}; shared={}; ledger=[]
        for i,t in enumerate((1,7,13,19)):
            for r in 'ab':
                fid=r+str(t); visible=i in (0,3); vis[r][fid]={first} if visible else set()
                pose=np.eye(4) if visible else np.diag([-1,1,-1,1])
                truth[fid]=dict(T_world_camera=pose)
                frames.append(dict(id=fid,robot_id=r,stamp_ns=t*10**9,K=np.eye(3),depth=np.ones((5,5))))
                local[fid]={r:r}; shared[fid]={}
                samples[fid]={r:(Counter({first:10}),10)} if visible else {}
                ledger.append([fid,[]])
        with tempfile.TemporaryDirectory() as tmp, patch('object_truth.ObjectTruth.from_sdf',return_value=model):
            p=Path(tmp); (p/'world').mkdir()
            info=dict(id='rendezvous_maze_v1',route_variant='atrium-revisit',furnishings='detailed',phases=[dict(id=k) for k in PHASES])
            (p/'world'/'scene.json').write_text(json.dumps(dict(benchmark=info)))
            (p/'route.json').write_text(json.dumps(dict(run_id=p.name,scenario_id=info['id'],status='completed',windows=windows)))
            report=grade(p,dict(frames=truth),frames,vis,samples,local,shared,ledger,None,node_names)
        self.assertEqual(report['eligible_both'],1)
        self.assertEqual(report['shared_on_return'],dict(actual_native=0,actual_scene_graph=None,prefix_scene_replay=0))
        self.assertIsNone(report['shared_retention']['actual_scene_graph'])
        self.assertEqual(report['shared_retention']['actual_native']['shared_neither'],1)
        self.assertTrue(report['targets'][first]['by_source']['a']['raw_local']['id_retained'])
        self.assertIsNone(report['targets'][TARGETS[1]]['same_shared_id_on_return']['actual_native'])

    def test_shared_on_return_is_not_shared_id_retention(self):
        same=shared_retention([({'s','a'},{'s','b'}),({'s'},{'s'})])
        self.assertEqual((same['state'],same['surviving_shared_ids']),('same_id_retained',['s']))
        changed=shared_retention([({'old'},{'new'}),({'old'},{'new','other'})])
        self.assertEqual(changed,dict(state='switched_id',before_shared_ids=['old'],after_shared_ids=['new'],surviving_shared_ids=[]))
        self.assertEqual(shared_retention([(set(),{'g'}),({'g'},{'g'})])['state'],'new_shared')
        self.assertEqual(shared_retention([({'g'},{'g'}),({'g'},set())])['state'],'lost_shared')
        self.assertIsNone(shared_retention([({'s'},{'s'})]))


if __name__=='__main__':unittest.main()

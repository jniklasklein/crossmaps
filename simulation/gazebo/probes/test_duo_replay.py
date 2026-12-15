import unittest
from unittest.mock import Mock, patch

import numpy as np

from duo_policy import Decisions, plan
from duo_replay import compare, score
from duo_tracking import align
from test_s3e_replay import view


def frames():
    return [view(i, 'rover_a' if i%2==0 else 'rover_b', .22*(i//2)) for i in range(10)]


class TestPair(unittest.TestCase):
    def test_isolation(self):
        with self.assertRaises(ValueError):
            compare(frames()+[view(10,'rover_c',0)],{},{})

    def test_planner(self):
        data = frames()
        order = {(i,j):k for k,(i,j) in enumerate(
            ( (i,j) for i in range(10) for j in range(10) if i%2!=j%2 ))}
        visits = [i%2 for i in range(10)]
        schedules = plan(data,order,visits)
        self.assertEqual(schedules['first'],schedules['early1'])
        self.assertEqual(schedules['full'],order)
        for family in ['early','pick','joint','pooled']:
            last = set()
            for n in range(1,5):
                chosen = schedules[family+str(n)]
                picked = {t for _,t in chosen}
                self.assertLessEqual(len(picked),2*n)
                self.assertTrue(last<=picked)
                self.assertEqual(chosen,{p:k for p,k in order.items() if p[1] in picked})
                if family!='pooled':
                    for r in (0,1):
                        self.assertLessEqual(sum(t%2==r for t in picked),n)
                last = picked
        for f in data:
            f.pop('depth')
            f.pop('surfaces')
        self.assertEqual(schedules,plan(data,order,visits))
        self.assertEqual(set(plan(data,order,list(range(10)))),{'full','first'})

    def test_byte_caps_are_per_pair(self):
        data = frames()
        order = {(i,j):10*i+j for i in range(10) for j in range(10) if i%2!=j%2}
        sizes = {i:10+i*i for i in range(len(data))}
        schedules = plan(data,order,[i%2 for i in range(10)],sizes)
        def cost(name):
            targets = {t for _,t in schedules[name]}
            return len(targets),sum(sizes[t] for t in targets)
        for n in '1234':
            count,cap = cost('early'+n)
            for name in ['bounded','balanced']:
                packets,size = cost(name+n)
                self.assertLessEqual(packets,count)
                self.assertLessEqual(size,cap)

    def test_reverse_direction(self):
        data = frames()[:4]
        obj = Decisions.__new__(Decisions)
        obj.trial = Mock()
        obj.frames = data
        obj.origins = np.stack([f['T_local_camera'] for f in data])
        obj.inverse = np.linalg.inv(obj.origins)
        T = np.eye(4)
        T[0,3] = 1.
        obj.poses = {(0,1):T,(3,2):np.linalg.inv(T)}
        self.assertTrue(obj._motion((0,1),(3,2)))
        obj.poses[3,2] = T
        self.assertFalse(obj._motion((0,1),(3,2)))

    def test_material_uses_target_first(self):
        obj = Decisions.__new__(Decisions)
        obj.frames = frames()[:2]
        T = np.eye(4)
        T[0,3] = 1.
        obj.poses = {(0,1):T}
        obj.history = Mock()
        with patch('duo_policy.contradiction') as veto:
            obj._test((0,1))
            veto.assert_called_once_with(obj.frames[1],obj.frames[0],T)
            obj.history._edge.assert_called_once_with('0','1',T)

    def test_independence_and_guards(self):
        a,b = (0,1),(3,2)
        obj = Decisions.__new__(Decisions)
        obj.frames = frames()[:4]
        obj.origins = np.stack([f['T_local_camera'] for f in obj.frames])
        obj.poses = {a:np.eye(4),b:np.eye(4)}
        obj.motion = Mock(return_value=True)
        obj.coverage = Mock()
        obj.test = Mock(return_value=(True,True))
        def pick(value=.5,visits=(0,1,0,1),veto=False,keys=(a,b)):
            obj.coverage.fraction.return_value = value
            return obj.decide(dict.fromkeys(keys),[],[],visits,{a:veto,b:False})['selected']['duo']
        self.assertIsNotNone(pick())
        self.assertIsNone(pick(.5001))
        self.assertIsNone(pick(None))
        self.assertIsNone(pick(visits=(0,1,2,1)))
        self.assertIsNone(pick(veto=True))
        self.assertIsNone(pick(keys=[a]))
        obj.origins[2:,0,3] = .1199
        self.assertIsNone(pick())
        obj.origins[2,0,3] = .12
        self.assertIsNotNone(pick())
        obj.test.return_value = True,False
        self.assertIsNone(pick())

    def test_mixed_grades(self):
        pick = {'pairs':[(0,1),(3,2)]}
        report = dict(order=list('abcd'),results={'full':dict(selected={'duo':pick})})
        for grade in ('wrong','unscored','correct'):
            score(report,{(0,1):'correct',(3,2):grade},None,lambda *args:args[-1])
            self.assertEqual(pick['outcome'],grade)

    def test_trajectory_rigid_not_scale(self):
        points = np.array([[0,0,0],[1,0,0],[0,2,0],[0,0,1.]])
        ref = points[:,[1,2,0]] + 2.
        self.assertAlmostEqual(align(points,ref),0.)
        self.assertGreater(align(points*2,ref),.1)
        self.assertGreater(align(-points,ref),.1)
        with self.assertRaises(ValueError):
            align(points,ref[1:])

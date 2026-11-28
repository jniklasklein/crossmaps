import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collab_revision import MAX_EDGES, MAX_REPRESENTATIVES, decide_revision


def pose(x=0, yaw=0):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c,-s,0,x],[s,c,0,.0],[0,0,1,.0],[0,0,0,1.]], dtype=float)


class Graph:
    def __init__(self):
        self.frames, self.edges = {}, {}

    def add(self, key, offset=0, a=0, b=0, *, reverse=False, active=False,
            yaw=0., reuse_b=None, operator=False, rejected=False):
        f, g = key+'a', reuse_b or key+'b'
        for k,x,src,y in ((f,a,'a',yaw),(g,b,'b',0.)):
            if k not in self.frames:
                self.frames[k] = dict(id=k, source_id=src, stamp_ns=len(self.frames),
                                      T_local_camera=pose(x,y))
        z = np.linalg.inv(self.frames[f]['T_local_camera']) @ pose(offset) @ self.frames[g]['T_local_camera']
        self.edges[key] = dict(kind='loop', active=active, operator_decision=operator,
                               state='rejected' if rejected else ('accepted' if active else 'verified'),
                               target_session='b' if reverse else 'a', source_session='a' if reverse else 'b',
                               target_frame=g if reverse else f, source_frame=f if reverse else g,
                               T_targetcamera_sourcecamera=np.linalg.inv(z) if reverse else z)

    def decide(self, prior=None):
        value = decide_revision(self.frames, self.edges, ['b','a'], prior)
        json.dumps(value, allow_nan=False)
        return value

    def apply(self, decision):
        if decision['action'] in ('withdraw','switch'):
            for key, edge in self.edges.items():
                edge['active'] = key in decision['selected']


class RevisionPolicyTests(unittest.TestCase):
    def test_wrong_seed_withdraws_then_switches_with_one_rover_moving(self):
        g=Graph()
        g.add('bad', active=True)
        g.add('alt1', 9, a=1.)
        self.assertEqual(g.decide()['action'], 'keep')
        g.add('alt2', 9, a=2., reverse=True)
        d=g.decide()
        self.assertEqual((d['action'],d['hold'],d['incumbent_support'],d['challenger_support']),
                         ('withdraw',True,1,2))
        g.apply(d)
        # A stale-but-replayed decision cannot bootstrap during the tie.
        nxt=g.decide(json.loads(json.dumps(d)))
        self.assertEqual((nxt['action'],nxt['hold']),('keep',True))
        g.add('alt3', 9, a=3.)
        pending=g.decide(nxt)
        self.assertEqual((pending['action'],pending['hold'],pending['reason']),
                         ('keep',True,'awaiting_fresh_prediction_check'))
        self.assertEqual(g.decide(pending)['action'],'keep')
        g.add('alt4', 9, a=4.)
        switch=g.decide(json.loads(json.dumps(pending)))
        self.assertEqual((switch['action'],switch['hold']),('switch',False))
        self.assertEqual(set(switch['selected']), {'alt1','alt2','alt3','alt4'})
        g.apply(switch)
        self.assertEqual(g.decide(switch)['action'], 'keep')
        self.assertFalse(g.edges['bad']['active'])
        self.assertTrue('bad' in g.edges)

    def test_do_not_move_good_map_for_occlusion_or_stationary_alias_repeats(self):
        g=Graph()
        for i in range(3):
            g.add('true'+str(i), 4.,a=i,active=True)
        for i in range(18):
            # New RGB-D acquisitions with biased registration but one view.
            g.add('alias'+str(i), -5., a=.02*(i%3), yaw=i*.2)
        d=g.decide()
        self.assertEqual((d['action'],d['hold'],d['incumbent_support'],d['challenger_support']),
                         ('keep',False,3,1))
        # One additional independent contrary observation is recorded, not
        # enough to defeat a three-site incumbent.
        g.add('outlier',-5.,a=2.)
        self.assertTrue(g.decide()['challenged'])
        self.assertEqual(g.decide()['action'],'keep')

    def test_drift_budget_bridges_modest_drift_not_separate_rooms(self):
        g=Graph()
        for i,delta in enumerate((0.,.22,.48)):
            g.add('good'+str(i),.5+delta,a=i*3.0,b=i*2.9,reverse=i%2==1,active=i==0)
        g.add('bad1',9.,a=3.)
        g.add('bad2',9.,a=4.)
        d=g.decide()
        self.assertEqual((d['incumbent_support'],d['challenger_support'],d['action']), (3,2,'keep'))

    def test_shared_source_image_cannot_supply_independent_witnesses(self):
        g=Graph()
        g.add('active',active=True)
        for i in range(5):
            g.add('alias'+str(i),9.,a=i, reuse_b='reused')
        self.assertEqual((g.decide()['action'],g.decide()['challenger_support']), ('keep',1))

    def test_manual_and_session_boundaries_and_never_force_initial_alignment(self):
        g=Graph()
        for i in range(4):
            g.add('a'+str(i),9.,a=i,reverse=bool(i%2))
        self.assertEqual(g.decide()['reason'],'no_incumbent')
        g.add('manual',active=True,operator=True)
        self.assertEqual(g.decide()['reason'],'operator_pin')
        g.edges['manual'].update(active=False,state='rejected')
        self.assertEqual(g.decide({'hold':True,'sessions':['old_a','old_b']})['reason'],'no_incumbent')
        for key in ('a1','a2','a3'):
            g.edges[key]['operator_decision']=True
            g.edges[key]['state']='rejected'
        g.add('ok',active=True)
        self.assertEqual(g.decide()['challenger_support'],1)
        g.edges['ok'].pop('T_targetcamera_sourcecamera')
        self.assertEqual(g.decide()['reason'],'unscorable_active_measurement')

    def test_tie_stays_unmerged_and_former_incumbent_can_win_again(self):
        g=Graph()
        for i in range(3):
            g.add('oa'+str(i),0.,a=i,active=True)
            g.add('rb'+str(i),9.,a=i)
        d=g.decide()
        self.assertEqual(d['action'],'withdraw')
        g.apply(d)
        self.assertTrue(g.decide(d)['hold'])
        g.add('oa3',0.,a=3)
        self.assertTrue(g.decide(d)['hold'])
        g.add('oa4',0.,a=4)
        pending = g.decide(d)
        self.assertTrue(pending['hold'])
        g.add('oa5',0.,a=5)
        won = g.decide(pending)
        self.assertEqual(won['action'],'switch')
        self.assertEqual(set(won['selected']),{'oa'+str(i) for i in range(6)})

    def test_backfill_partial_freshness_and_repeat_cannot_verify_prediction(self):
        g=Graph()
        g.add('wrong',active=True)
        for i in range(3):
            g.add('ok'+str(i),8.,a=i)
        # Captures already visible when issuing the prediction, but not yet
        # verified: max seen capture time must include these frames too.
        g.add('backlog',8.,a=5)
        saved=g.edges.pop('backlog')
        held=g.decide()
        self.assertEqual((held['action'],held['hold']),('withdraw',True))
        g.apply(held)
        g.edges['backlog']=saved
        self.assertEqual(g.decide(held)['action'],'keep')
        g.add('mixed',8.,a=6,reuse_b='backlogb',reverse=True)
        self.assertEqual(g.decide(held)['action'],'keep')
        g.add('repeat',8.,a=2.05)
        self.assertEqual(g.decide(held)['action'],'keep')
        g.add('new',8.,a=7)
        self.assertEqual(g.decide(held)['action'],'switch')

    def test_new_contradiction_disarms_pending_even_if_new_support_in_same_batch(self):
        g=Graph()
        g.add('wrong',active=True)
        for i in range(3):
            g.add('good'+str(i),8.,a=i)
        held=g.decide()
        g.apply(held)
        g.add('counter',0.,a=0)
        g.add('fresh',8.,a=4)
        reset=g.decide(held)
        self.assertEqual((reset['action'],reset['reason']),('keep','pending_reset_by_contradiction'))
        self.assertGreater(reset['pending']['watermark_ns']['b'],held['pending']['watermark_ns']['b'])
        self.assertEqual(g.decide(reset)['action'],'keep')
        g.add('newer',8.,a=5)
        self.assertEqual(g.decide(reset)['action'],'switch')

    def test_bounded_and_deterministic(self):
        g=Graph()
        for i in range(MAX_EDGES+32):
            g.add(str(i),0.,a=i%3,reverse=bool(i%2),active=True)
        d=g.decide()
        self.assertEqual(d['compared'],MAX_EDGES)
        self.assertTrue(d['budget_limited'])
        self.assertEqual(d['action'],'keep')
        g.edges=dict(reversed(list(g.edges.items())))
        self.assertEqual(g.decide(), d)

    def test_strong_incumbent_is_not_irreversible_because_of_display_budget(self):
        g=Graph()
        for i in range(8):
            g.add('aa'+str(i),0.,a=i,active=True)
        for i in range(10):
            g.add('bb'+str(i),9.,a=i)
        d=g.decide()
        self.assertEqual((d['action'],d['incumbent_support'],d['challenger_support']),('withdraw',8,10))
        g.apply(d)
        g.add('bb10',9.,a=10)
        switched=g.decide(d)
        self.assertEqual(switched['action'],'switch')
        self.assertLessEqual(len(switched['selected']),MAX_REPRESENTATIVES)

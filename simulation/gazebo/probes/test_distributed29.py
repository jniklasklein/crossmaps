"""Protocol tests: budgets, privacy, causality and second-slot feedback."""
from concurrent.futures import ThreadPoolExecutor
import unittest
from unittest.mock import patch as mock
import numpy as np

import collab_distributed29 as p
from collab_scene_pipeline import _nbytes
from memory_replay29 import schedule
from memory_cache29 import select
from test_memory29 import view, patch


def scene(n):
    rows = []
    for i in range(n):
        for r in ('a', 'b', 'c'):
            f = view(r+str(i), patch('x', 'one'), patch('y','two',(1,0),(0,1,0)),
                     patch('z','three',(0,1),(0,0,1)))
            f.update(robot_id=r, source_id=r+':1', arrival_s=i)
            rows.append(f)
    return rows


class ProtocolTest(unittest.TestCase):
    def test_image_only_cache_control(self):
        wallet = p.Wallet(True)
        images = ['first', 'second', 'third', 'fourth']
        self.assertEqual(select([], wallet), [])
        self.assertEqual(select(images, wallet), images[:2])
        for key in ('first', 'fourth', 'third'):
            wallet.advertise(key, 10)
            self.assertTrue(wallet.buy(key, (100, 200)))
        self.assertEqual(select(images[:1], wallet), images[:1])
        self.assertEqual(select(images[:2], wallet), images[:2])
        self.assertEqual(select(images, wallet), ['first', 'third'])

    def test_exact_credit_and_separate_subscribers(self):
        a,b = p.Wallet(True),p.Wallet(True)
        sizes = (1000,2000)
        cost = sum(sizes)+sum(_nbytes('get','x',[k])+_nbytes(k,'x')
                              for k in ('geometry','context'))
        for offset,w in enumerate((a,b)):
            w.advertise('x',p.CREDIT-_nbytes('announce','x')-cost+offset)
        self.assertTrue(a.buy('x',sizes))
        self.assertFalse(b.buy('x',sizes))
        self.assertFalse(b.seen)
        a.context('x',sizes)
        self.assertEqual(a.remaining,0)
        self.assertTrue(a.buy('x',sizes))
        a.context('x',sizes)
        self.assertEqual(a.remaining,0)
        self.assertEqual(a.stats['cache_hits'],1)
        with self.assertRaises(ValueError):
            b.context('x',sizes)

    def test_anchor_only_if_bought_and_not_vetoed(self):
        own,peer=map(p.Archive,scene(1)[:2])
        first,second,_,_,extra,_ = scene(2)
        own.add(first,(10,10))
        for f in (second,extra):
            peer.add(f,(10,10))
        def verify(q,t,w):
            w.context(t,(10,10))
            return dict(T=np.eye(4).tolist(),context=dict(veto=veto))
        for veto in (True,False):
            with mock.object(p,'rank',return_value=['b1']) as select:
                w=p.Wallet(False)
                targets,_=p.request('Q',w,first,own,peer,['b0','b1'],[object()],verify)
                self.assertEqual(targets,['b0','b1'])
                args=select.call_args.kwargs
                self.assertEqual(args['exclude'],{'b0'})
                if veto:
                    self.assertIsNone(args['first_pose'])
                else:
                    np.testing.assert_allclose(args['first_pose'],np.eye(4))
        with mock.object(p,'rank',return_value=['b1']) as select:
            targets,_=p.request('QL',p.Wallet(True),first,own,peer,['b0','b1'],[object()],verify)
            self.assertFalse(targets)
            self.assertIsNone(select.call_args.kwargs['first_pose'])

    def test_same_prefix_and_no_free_future_credit(self):
        class Service:
            def __init__(self,frames):
                self.fits = {}
                self.lengths = {f['id']:(p.CREDIT, 250) for f in frames}

            @staticmethod
            def verify(q,t,wallet):
                assert (t,'geometry') in wallet.seen
                return None

        def run(frames):
            with ThreadPoolExecutor(2) as pool:
                arms=schedule(frames,Service(frames),pool)
            return {a.arm:a for a in arms}

        prefix=run(scene(2))
        longer=run(scene(4))
        for k,r in prefix.items():
            self.assertEqual(len(r.queries),12)
            self.assertEqual(r.queries,longer[k].queries[:12])
            self.assertEqual(r.modes,longer[k].modes[:len(r.modes)])
            if k.endswith('L'):
                self.assertFalse(any(t for _,_,t in r.queries[:6]))
                self.assertTrue(all(len(t)==1 for _,_,t in r.queries[6:]))
            else:
                self.assertTrue(all(len(t)==1 for _,_,t in r.queries[:6]))

    def test_isolated_and_empty_graph_fallback(self):
        own,peer=map(p.Archive,scene(1)[:2])
        f=scene(1)[0]
        self.assertEqual(p.request('Q',p.Wallet(False),f,own,peer,[],[],None),([],[]))
        for arm in p.ARMS:
            self.assertEqual(p.choose(arm,p.Wallet(False),None,None,'q',['a','b'],[],None),['b'])

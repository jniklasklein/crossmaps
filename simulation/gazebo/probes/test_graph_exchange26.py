"""Protocol tests independent of the private Outdoor archives."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from graph_charge26 import load_seal
from graph_exchange26 import Link, choose, forecast, schedule, scores, verify_background
from graph_packets26 import decode, packet, sketch, texture
from paired_prepare import ORDER


def centre(x=0., words=(1,2)):
    level = np.eye(4)
    level[0,3] = x
    return dict(words=np.array(words,np.int32), level=level,
                nodes=np.empty((0,5)), confidence=np.empty(0),
                cost=dict(summary=20, context=50, gray=100,
                          texture=100000, layout=100))


class Exchange(unittest.TestCase):
    def test_exact_cost_and_no_unreleased_queries(self):
        link = Link(1)
        cost = {'summary':5,'test':100}
        with self.assertRaises(ValueError):
            link.fetch('k',('test',),cost)
        link.reveal('k',cost)
        self.assertTrue(link.fetch('k',('test',),cost))
        left = 1024-5-100-len(packet('k','test'))
        self.assertEqual(link.left,left)
        self.assertTrue(link.fetch('k',('test',),cost))
        self.assertEqual(link.left,left)
        self.assertFalse(link.fetch('k',('other',),{'other':left}))
        self.assertNotIn(('k','other'),link.have)
        self.assertEqual(sum(link.paid.values())+link.left,1024)

    def test_packet_integrity(self):
        desc = np.ones((1,128),np.uint8)
        row = dict(ids=[0],index=[3],xyz=np.zeros((1,3)),
                   desc=np.sqrt(desc.astype(np.float32)/128))
        self.assertTrue(texture(row,desc))
        with self.assertRaises(ValueError):
            texture(row,desc*0)
        code = sketch(row)
        np.testing.assert_array_equal(decode(code),decode(code*10))
        self.assertEqual(len(decode(code)),4)

    def test_new_competitor_changes_request_not_approval(self):
        d = {k:centre(x) for k,x in zip('abcqst',[0,0,20,0,20,0])}
        l = Link(None)
        l.catalog = ['s','t']
        sim = {'q':{'s':.9,'t':.7}}
        self.assertEqual(choose('active',l,'q',['s'],d,sim)[0][0],'s')
        l.priors = [('a','b',np.eye(4))]
        self.assertEqual(choose('active',l,'q',['s'],d,sim)[0][0],'t')
        l.priors.append(('a','c',np.eye(4)))
        _,rivals = forecast(l,'q',l.catalog,d)
        self.assertTrue(rivals)
        # Repeated votes for the same placement do not create a rival.
        l.priors = l.priors[:1]*4
        self.assertFalse(forecast(l,'q',l.catalog,d)[1])

    def test_solver_never_sees_unpaid_pairs_or_future_words(self):
        a,b = ORDER[:2]
        timeline = [(0,b,'k'),(1,a,'q'),(2,b,'x')]
        d = {'k':centre(words=(3,)), 'q':centre(), 'x':centre()}
        rows,trace,cost = schedule(timeline,{},d,scores(d),
            lambda *args: self.fail('Unpaid solver invocation'), 'active', 1)
        self.assertEqual(rows,[])
        self.assertEqual(cost['blocked'],2)
        self.assertTrue(all(not t[3] for t in trace))
        def abstain(q,k,mode):
            return dict(texture=None,local=None,graph=None)
        r,_,_ = schedule(timeline,{},d,scores(d),abstain,'active',None)
        self.assertEqual([x['keys'] for x in r],[['q','k'],['x','q']])

    def test_reject_modified_prediction(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            (folder/'seal.json').write_text(json.dumps({'hashes':{'mode':'bad'}}))
            (folder/'mode.json').write_text('{}')
            with self.assertRaises(ValueError):
                load_seal(folder)

    def test_preserve_discovery_and_optional_third(self):
        d = {k:centre(x) for k,x in zip('pqtuvw',[0,0,1,18,23,1])}
        l = Link(None)
        l.catalog = ['t','u','v']
        self.assertEqual(choose('extend',l,'q',['v','u'],d,{})[0],['v','u'])
        l.priors = [('p','w',np.eye(4))]
        self.assertEqual(choose('light',l,'q',['v','u'],d,{})[0],['v','t'])
        self.assertEqual(choose('extend',l,'q',['v','u'],d,{})[0],['v','u','t'])
        self.assertEqual(choose('extend',l,'q',['v','t'],d,{})[0],['v','t'])

    def test_first_proof_changes_only_later_requests_in_that_direction(self):
        a, b = ORDER[:2]
        events = [(1,b,'b0'), (2,a,'a0'), (3,b,'b1'), (4,a,'a1'), (5,b,'b2')]
        directory = {k:centre() for _,_,k in events}
        for data in directory.values():
            data['cost']['roman'] = 300
        candidates = {('a0',b):['b0'], ('a1',b):['b1'], ('b2',a):['a0']}
        def solve(q,k,mode):
            return dict(texture=None, local=dict(count=5), roman=dict(count=3))
        rows,_,cost = schedule(events,candidates,directory,{},solve,'bridge',None,
                               confirmed=lambda history: bool(history))
        self.assertEqual([r['graph'] is not None for r in rows],[True,False,True])
        self.assertTrue(all(r['local'] for r in rows))
        self.assertEqual(cost['packets']['roman'],600)
        # A returned single fit alone is not a proof.
        _,_,cost = schedule(events,candidates,directory,{},solve,'bridge',None,
                            confirmed=lambda history: False)
        self.assertEqual(cost['packets']['roman'],900)

    def test_background_witness_charges_support_and_checks_spread(self):
        part = dict(xyz=np.array([[0,0,0],[1,0,0],[2,0,0],[5,0,0]]),
                    desc=np.eye(4,dtype=np.float32),index=np.arange(4))
        pose = dict(T=np.eye(4),support=[[10],[15]])
        fit = verify_background(part,part,pose)
        self.assertEqual(fit['support'],[[0,1,2,3,10],[0,1,2,3,15]])
        self.assertEqual(pose['support'],[[10],[15]])
        self.assertIsNone(verify_background(part,dict(part,xyz=part['xyz']+.5),pose))
        part['xyz'][-1,0] = 3
        self.assertIsNone(verify_background(part,part,pose))


if __name__ == '__main__':
    unittest.main()

import unittest

from annex_link import Revisit, experiment


class LinkTest(unittest.TestCase):
    def setUp(self):
        self.arm = dict(top2={'q':['x','y'],'r':['x']},summary_bytes=100000,
                        top2_evidence_bytes=70000,hits={'2':1},false_checks=1)
        self.sizes = {'x':50000,'y':20000}

    def test_coalesce_and_account(self):
        warm = Revisit(100000,self.sizes)
        jobs = warm.replay(self.arm,False)
        cold = Revisit(100000,self.sizes)
        later = cold.replay(self.arm,True)
        self.assertEqual(len(jobs),3)
        self.assertEqual(jobs[0][0],jobs[1][0])
        self.assertEqual(cold.radio.delivered['request'],2)
        self.assertEqual(cold.radio.delivered['report'],3)
        self.assertGreater(later[0][0]-jobs[0][0],8)
        self.assertEqual(cold.radio.wire-warm.radio.wire,cold.radio.by_kind['bank'])

    def test_repeated_hits_and_errors_do_not_count_as_more_queries(self):
        rows = experiment(dict(results=[dict(name='trial',arms={'g':self.arm})],
                      evidence_bytes=self.sizes,checks={'q':{'x':dict(correct=True),'y':dict(correct=True)},
                                                        'r':{'x':dict(ok=True,correct=False)}}))
        self.assertEqual(len(rows),6)
        for row in rows:
            self.assertEqual(row['hits']['30'],1)
            self.assertEqual(row['wrong_fits']['30'],1)
            self.assertEqual(row['bytes'],sum(row['packet_bytes'].values()))

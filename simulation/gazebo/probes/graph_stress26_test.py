"""Protocol invariants independent of archived sensor data."""
from types import SimpleNamespace
import unittest

import numpy as np

import graph_stress26 as stress


class ProtocolTest(unittest.TestCase):
    def test_fragment_boundary_and_cache(self):
        base = 4+len(stress.encode(['example',[]]))
        self.assertEqual(stress.message('example',[],stress._FRAGMENT-base),
                         stress._FRAGMENT+stress._HEADER)
        self.assertEqual(stress.message('example',[],stress._FRAGMENT-base+1),
                         stress._FRAGMENT+2*stress._HEADER+1)
        hit = stress.evidence_cost(['a','b'],(1,0),0)
        self.assertGreater(hit,0)
        self.assertEqual(stress.evidence_cost(['a','b'],(1,0),555),hit+555)

    def test_budget_does_not_credit_a_future_fit(self):
        first,last = (2,1),(3,0)
        paid = (stress.MIB-12,first,False,True)
        trace = 12,[paid,(1,last,True,True)],(first,last)
        self.assertEqual(stress.capped(trace,1),(stress.MIB,[paid],None))
        self.assertEqual(stress.capped(trace,None),(stress.MIB+1,trace[1],trace[2]))

    def test_veto_memory_never_uses_an_unrequested_fit(self):
        # The third intended check is not actually a geometrically valid
        # certificate; isolate scheduling here by mocking the native judge.
        matches = [(3,0),(4,1),(5,2)]
        bank = dict(replies=[{i:10+i for i in range(3)}]*2,
                    fits={p:dict(ok=True) for p in matches},
                    veto=lambda q,t:q==3)
        seen = []
        survey = object.__new__(stress.Survey)
        survey.bank, survey.sizes = bank, [10]*6
        survey.dir = SimpleNamespace(ids=list('abcdef'),visits=[0]*3+[3]*3,
                                     rivals=lambda a,v:[None,(1.,None)])
        survey.witness = lambda p:seen.append(p) or []
        survey.promotes = lambda a,b:True
        _,journal,proof = survey.replay(range(6),matches,{0,3},'passive_memory')
        self.assertEqual(len(journal),1)
        self.assertIsNone(proof)
        self.assertFalse(seen)
        _,_,proof = survey.replay(range(6),matches,{0,3},'passive')
        self.assertEqual(proof,tuple(matches[1:]))
        _,journal,proof = survey.replay(range(6),matches,{0,3},'strict_memory')
        self.assertFalse(journal)
        self.assertIsNone(proof)
        _,journal,proof = survey.replay(range(6),matches[1:]+matches[:1],{0,3},'passive_memory')
        self.assertEqual(proof,tuple(matches[1:]))
        self.assertEqual(len(journal),2)

    def test_material_directory_matches_fp16_similarity(self):
        frames = [{'rgb':x} for x in np.random.default_rng(42).integers(
            0,256,(3,100,100,3),dtype=np.uint8)]
        hist = np.array([stress.color_vector(f) for f in frames]).astype(np.float32)
        dino = np.eye(3)
        self.assertTrue(np.allclose(stress.material_score(frames,dino),
                                    (stress.similarity(hist)+dino)*.5))

    def test_unknown_not_correct(self):
        self.assertEqual(stress.verdict(['correct','unscored']),'unknown')
        self.assertEqual(stress.verdict(['unscored','wrong']),'wrong')


if __name__=='__main__':
    unittest.main()

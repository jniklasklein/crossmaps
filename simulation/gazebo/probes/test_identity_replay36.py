"""Replay invariants, independent of recorded images and reference labels."""
import unittest

import numpy as np

import identity_replay36 as replay


def prediction():
    rows = [('a','x',np.eye(4)), ('b','y',np.eye(4)), ('c','z',np.eye(4))]
    fits = [dict(q=q,t=t,T=T,context=dict(veto=False)) for q,t,T in rows]
    fits.append(dict(q='b',t='z',T=np.eye(4),context=dict(veto=True,deferred=True)))
    queries = [['a','peer',['x','z']], ['b','peer',['y','z']], ['c','peer',['z']]]
    proofs = [dict(earlier=0,now=1),dict(earlier=0,now=2),dict(earlier=1,now=2)]
    return dict(rows=rows,queries=queries,proofs=proofs,fits=fits)


class IdentityReplayTest(unittest.TestCase):
    def test_wait_for_first_proof_not_first_measurement(self):
        events = replay.events(prediction(),{('a','z'):[]})
        self.assertEqual([e['state'] for e in events],
                         ['later','failed','confirmed','deferred','confirmed'])
        self.assertEqual([e['available'] for e in events],[3,2,3,4,5])
        self.assertTrue(events[1]['ranked'])
        self.assertIsNone(events[1]['T'])
        self.assertFalse(events[2]['ranked'])
        self.assertEqual(events[2]['pairs'],[])
        self.assertFalse(events[2]['T'].flags.writeable)

    def test_reject_unpaid_or_rejected_witness(self):
        with self.assertRaisesRegex(ValueError,'Unpaid'):
            replay.events(prediction(),{('x','a'):[]})
        pred = prediction()
        pred['fits'][0]['context']['veto'] = True
        with self.assertRaisesRegex(ValueError,'unavailable'):
            replay.events(pred,{})

    def test_disconnected_frames_keep_separate_component_ids(self):
        frames = {'a':dict(robot='A'),'b':dict(robot='B')}
        pred = dict(components=[['A'],['B']],poses={k:np.eye(4) for k in frames})
        result = replay.placed(frames,pred)
        self.assertNotEqual(result['a']['component'],result['b']['component'])
        self.assertNotIn('pose',frames['a'])
        pred['components'] = [['A','B'],['A']]
        with self.assertRaisesRegex(ValueError,'component'):
            replay.placed(frames,pred)

    def test_missing_descriptor_is_not_zero_similarity(self):
        for value in (None,np.empty(0),np.zeros(384)):
            self.assertIsNone(replay._vector(dict(dino=value),'dino',384))
        with self.assertRaisesRegex(ValueError,'Invalid'):
            replay._vector(dict(dino=np.full(384,np.nan)),'dino',384)

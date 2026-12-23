"""The first fit changes the search, never the independent verification gate."""
import unittest
from unittest.mock import patch

import numpy as np

from collab_retrieval_exchange import replay_exchange
from collab_second_view import LocalChecks
from test_collab_backend import observation


def capture(key, seconds, x=0., axis=0):
    f = observation(key[0])
    f.update(id=key,arrival_s=seconds,source_id=key[0]+'-1')
    f['global_descriptor'] = np.eye(3)[axis]
    f['depth'].fill(2.)
    f['T_local_camera'][0,3] = x
    # A translated camera observing the same fronto-parallel plane.
    f['rgb'] = np.roll(f['rgb'],-round(x*125),axis=1)
    return f


def fit(q,t,mode):
    return dict(ok=True,reason='test',translation_sigma=.1,rotation_sigma=.1,
                T_target_source=np.linalg.inv(t['T_local_camera'])@q['T_local_camera'])


def inputs():
    # Earlier local view A1 never got a request: reverse-cold-start guard.
    # B0 is only sent when A2 is retained.
    return [capture('B0',0),capture('B1',1,axis=1),capture('B2',2,axis=2),
            capture('A0',3,axis=1),capture('A1',4,.16,axis=2),capture('A2',5)]


class SecondViewTests(unittest.TestCase):
    def play(self, frames, **kwargs):
        return replay_exchange(frames,'global',**dict(dict(admission='reuse',budget=1),**kwargs))

    @patch('collab_backend.Backend._verify_pair',autospec=True,
           side_effect=lambda self,q,t,m:fit(q,t,m))
    def test_paid_image_reused_independently_on_late_arrival(self, verify):
        arm = self.play(inputs(),bps=500000)
        self.assertEqual(len(arm['first_local']),1)
        self.assertEqual(arm['delivered']['evidence'],1)
        self.assertEqual(arm['delivered']['report'],2)
        self.assertEqual(verify.call_count,2)
        self.assertEqual([x['source'] for x in arm['checks']],['A2','A1'])
        self.assertEqual(arm['checks'][-1]['basis'],'witness_cache')
        self.assertGreater(arm['checks'][1]['time_s'],5.)
        self.assertTrue(all(len(x['targets'])<=1 for x in arm['queries']))
        self.assertEqual(arm['wire_bytes'],sum(arm['bytes_by_kind'].values()))

    @patch('collab_backend.Backend._verify_pair',autospec=True)
    def test_bad_second_fit_does_not_promote(self, verify):
        verify.side_effect = lambda _,q,t,m: (fit(q,t,m) if q['id']=='A2'
                                               else dict(ok=False,reason='test rejection'))
        arm = self.play(inputs())
        self.assertEqual(len(arm['witness_jobs']),1)
        self.assertFalse(arm['first_local'])

    @patch('collab_backend.Backend._verify_pair',autospec=True,
           side_effect=lambda self,q,t,m:fit(q,t,m))
    def test_adjacent_requires_no_projection_or_extra_fetch(self, verify):
        with patch('collab_second_view.rank_witnesses',side_effect=AssertionError):
            arm = self.play(inputs(),admission='adjacent')
        self.assertEqual(len(arm['first_local']),1)
        self.assertEqual(arm['delivered']['evidence'],1)
        self.assertEqual([x['source'] for x in arm['checks']],['A2','A1'])

    @patch('collab_backend.Backend._verify_pair',autospec=True)
    def test_witness_fetch_uses_spare_quota_after_miss(self, verify):
        verify.side_effect = lambda _,q,t,m: (fit(q,t,m) if q['id']=='A2'
                                               else dict(ok=False,reason='test rejection'))
        arm = self.play(inputs(),admission='witness',budget=2)
        self.assertEqual([job['action'] for job in arm['witness_jobs']],['reuse','fetch'])
        self.assertEqual(arm['delivered']['evidence'],2)
        self.assertEqual(arm['checks'][-1]['basis'],'fetched')
        self.assertEqual(arm['witness_jobs'][-1]['target'],arm['checks'][-1]['target'])
        self.assertEqual(arm['checks'][-1]['target'],'B2')
        self.assertTrue(all(len(x['targets'])<=2 for x in arm['queries']))
        self.assertFalse(arm['first_local'])

    def test_no_budget_and_no_download_no_check(self):
        for config in (dict(budget=0),dict(byte_cap=0),dict(bps=80000,deadline_s=5.1)):
            arm = self.play(inputs(),**config)
            self.assertFalse(arm['checks'])
            self.assertFalse(arm['witness_jobs'])
            self.assertFalse(arm['first_local'])

    @patch('collab_backend.Backend._verify_pair',autospec=True,
           side_effect=lambda self,q,t,m:fit(q,t,m))
    def test_stationary_or_stale_session_not_independent(self, verify):
        q,t = capture('A0',0),capture('B0',1)
        checker = LocalChecks()
        checker.measure(1.,q,t)
        moved = capture('A1',2,.16)
        wrong = [capture('A2',3),dict(moved,source_id='old'),
                 dict(moved,feature_space_id='other'),dict(moved,rgb=q['rgb'])]
        self.assertEqual(checker.candidates(wrong,checker.seeds[0]),[])

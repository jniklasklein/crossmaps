"""A loop prediction selects an independent check; it is not a measurement."""
import unittest
from unittest.mock import patch

import numpy as np

from collab_backend import Backend
from collab_geometry import verify_rgbd


def pose(x=0., y=0., angle=0.):
    T = np.eye(4)
    c, s = np.cos(angle), np.sin(angle)
    T[:2, :2] = [[c, -s], [s, c]]
    T[:2, 3] = [x, y]
    return T


class WitnessLaneTests(unittest.TestCase):
    def setUp(self):
        # A translated and rotated session relation. Inverting only the
        # translation or reusing the forward transform will miss the other view.
        self.b = Backend(dict(witness_search=True, shadow_mode=False, verifications_per_keyframe=0))
        self.rel = pose(6., -4., .65)
        new = pose(.4, -.2, -.1)
        self.a0 = self.capture('A', 1, pose(), vertical=True)
        self.b0 = self.capture('B', 1, self.rel, vertical=True)
        self.a1 = self.capture('A', 2, new)
        self.b1 = self.capture('B', 2, self.rel @ new)
        self.far = self.capture('B', 3, pose(99.))
        # Fixture for one measured, inactive hypothesis, in the same format
        # handed to the nomination lane by the verifier.
        self.edge = dict(id='prior', kind='loop', state='verified', active=False,
                         source=self.a0['submap_id'], target=self.b0['submap_id'],
                         source_frame=self.a0['id'], target_frame=self.b0['id'],
                         source_session=self.a0['source_id'], target_session=self.b0['source_id'],
                         T_targetlocal_sourcelocal=self.rel, corroborations=1)
        self.b.constraints['prior'] = self.edge
        self.b.candidates.clear()

    def capture(self, robot, seq, T, vertical=False):
        # Two large color bands yield abundant photometric overlap for a
        # correct predicted view, but no distinctive image features for PnP.
        h,w = 80,120
        rgb = np.full((h,w,3),48,np.uint8)
        if vertical:
            rgb[:, w//2:] = 208
        else:
            rgb[h//2:, :] = 208
        self.b.ingest(dict(robot_id=robot,session_id='s1',seq=seq,stamp_ns=seq*10**10,
                           T_local_camera=T, K=np.array([[100.,0.,w/2],[0.,100.,h/2],[0.,0.,1.]]),
                           rgb=rgb, depth=np.full((h,w),2.,np.float32), feature_space_id='f',
                           global_descriptor=np.array([1.,0.])))
        return self.b.keyframes[self.b.sessions[self.b.robots[robot]]['keyframe_ids'][-1]]

    def nominate(self, query, targets):
        return self.b._witness_nomination(query, [(t, self.b._scores(query,t)) for t in targets])

    def test_correctly_inverts_relation_when_query_is_edge_target(self):
        for query,target in ((self.a1,self.b1),(self.b1,self.a1)):
            with self.subTest(robot=query['robot_id']):
                proposal = self.nominate(query, [target])
                self.assertIsNotNone(proposal)
                self.assertEqual(proposal['proposal_basis'],'predicted_overlap_for_independent_check')
                self.assertEqual((proposal['source'],proposal['target']), (query['id'],target['id']))
                self.assertEqual(proposal['state'],'proposed')
                self.assertNotIn('T_target_source',proposal)
                self.assertNotIn('verification',proposal)
        self.assertFalse(self.edge['active'])

    def test_requires_compatible_current_sessions_and_independent_views(self):
        self.assertIsNone(self.nominate(self.a0,[self.b0]))
        self.assertIsNone(self.nominate(self.a1,[dict(self.b1,feature_space_id='other-model')]))
        self.b.robots['B'] = 'new-B-session'
        self.assertIsNone(self.nominate(self.a1,[self.b1]))
        # The ingestion/retrieval boundary also protects a retired query.
        with patch.object(self.b,'_witness_nomination') as call:
            self.b.config['verifications_per_keyframe'] = 2
            self.b._retrieve(self.b1)
            call.assert_not_called()

    def test_no_hints_from_held_withdrawn_active_or_operator_decided_pairs(self):
        revision_key = self.b._revision_key((self.a0['source_id'],self.b0['source_id']))
        self.b._revision_pairs[revision_key] = dict(hold=True)
        self.assertIsNone(self.nominate(self.a1,[self.b1]))
        self.b._revision_pairs.clear()
        for state in ('conflicting','rejected','corroborated'):
            self.edge['state'] = state
            self.assertIsNone(self.nominate(self.a1,[self.b1]),state)
        self.edge['state'] = 'verified'
        for overrides in (dict(active=True,state='accepted'),dict(operator_decision=True,state='rejected')):
            self.b.constraints['other'] = dict(self.edge, id='other', **overrides)
            self.assertIsNone(self.nominate(self.a1,[self.b1]),overrides)

    def test_manual_anchor_blocks_lane_even_when_original_loop_still_verified(self):
        self.b.constraints['pinned'] = dict(kind='anchor',active=True,
            source=self.a0['submap_id'],target=self.b0['submap_id'])
        self.assertIsNone(self.nominate(self.a1,[self.b1]))

    def test_real_unseeded_verifier_rejects_predicted_overlap_without_using_extra_slot_or_promoting(self):
        self.b.config['verifications_per_keyframe'] = 2
        # Give a non-overlapping descriptor lookalike the primary retrieval
        # slot. The witness lane must nominate the matching frustum *second*.
        priority = lambda source,target,cues: 100. if target is self.far else 0.
        before = set(self.b.constraints)
        with patch.object(self.b.verification_schedule,'live_priority',side_effect=priority), \
             patch('collab_backend.verify_rgbd',wraps=verify_rgbd) as verify:
            self.b._retrieve(self.a1)
        self.assertEqual(verify.call_count,2)
        first,second = verify.call_args_list
        self.assertIs(first.args[1],self.far)
        self.assertIs(second.args[0],self.a1)
        self.assertIs(second.args[1],self.b1)
        self.assertEqual(len(second.args),2)
        self.assertEqual(set(second.kwargs),{'min_inliers','min_overlap','max_rmse'})
        card = next(c for c in self.b.candidates.values()
                    if c.get('verification_basis')=='independent_overlap_search')
        self.assertFalse(card['verification']['ok'])
        self.assertEqual(card['state'],'rejected')
        self.assertEqual(set(self.b.constraints),before)
        self.assertEqual((self.edge['state'],self.edge['active'],self.edge['corroborations']),
                         ('verified',False,1))

    def test_discovery_only_budget_never_spent_on_witness_search(self):
        self.b.config['verifications_per_keyframe'] = 1
        with patch.object(self.b,'_witness_nomination') as lane, \
             patch('collab_backend.verify_rgbd',wraps=verify_rgbd) as verify:
            self.b._retrieve(self.a1)
        lane.assert_not_called()
        self.assertEqual(verify.call_count,1)

    def test_reserved_historical_round_defers_until_next_turn_without_displacing_primary_or_adding_checks(self):
        self.b.config['verifications_per_keyframe'] = 2
        self.b.verification_schedule.turn = 2
        history_pair = self.b._proposal(self.a0,self.far,self.b._scores(self.a0,self.far),'history')
        priority = lambda source,target,cues: 100. if target is self.far else 0.
        with patch.object(self.b.verification_schedule,'live_priority',side_effect=priority), \
             patch.object(self.b,'_next_backfill',return_value=history_pair) as history, \
             patch.object(self.b,'_witness_nomination',wraps=self.b._witness_nomination) as nominate, \
             patch('collab_backend.verify_rgbd',wraps=verify_rgbd) as verify:
            self.b._retrieve(self.a1)
            history.assert_called_once()
            nominate.assert_called_once()
            self.assertEqual(verify.call_count,2)
            self.assertEqual(history_pair['verification_basis'],'historical_backfill')
            self.assertEqual(self.b.verification_schedule.backfilled,1)
            queued = self.b._deferred_witness
            self.assertEqual((queued['source'],queued['target']), (self.a1['id'],self.b1['id']))
            self.assertEqual(queued['witness_seed_id'],self.edge['id'])
            self.assertNotIn('verification',queued)
            # Next capture is from a different viewpoint and the other rover:
            # the queued earlier pair must neither be lost nor take its primary slot.
            self.b._retrieve(self.b0)
            self.assertEqual(verify.call_count,4)  # exactly 2 + 2, never a fifth
            third, fourth = verify.call_args_list[2:]
            self.assertIs(third.args[0],self.b0)
            self.assertIs(fourth.args[0],self.a1)
            self.assertIs(fourth.args[1],self.b1)
            self.assertEqual(nominate.call_count,1)
        self.assertIsNone(self.b._deferred_witness)
        self.assertEqual(queued['verification_basis'],'independent_overlap_search')
        self.assertEqual(queued['state'],'rejected')
        self.assertFalse(self.edge['active'])

    def test_saved_witness_invalidated_before_spending_a_verifier_slot(self):
        queued = self.nominate(self.a1,[self.b1])
        self.assertIsNotNone(queued)
        def assert_dropped():
            self.b._deferred_witness = queued
            with patch('collab_backend.verify_rgbd') as verify:
                self.assertIsNone(self.b._consume_deferred_witness())
                verify.assert_not_called()
            self.assertIsNone(self.b._deferred_witness)

        with patch.dict(self.edge, operator_decision=True,state='rejected'):
            assert_dropped()
        with patch.dict(self.b.constraints, another=dict(self.edge,id='another',operator_decision=True,state='rejected')):
            assert_dropped()
        with patch.dict(self.b.robots, B='replacement-session'):
            assert_dropped()
        with patch.dict(self.b.constraints, anchor=dict(kind='anchor',active=True,
                        source=self.a0['submap_id'],target=self.b0['submap_id'])):
            assert_dropped()
        pair = self.b._revision_key((self.a0['source_id'], self.b0['source_id']))
        with patch.dict(self.b._revision_pairs,{pair:{'hold':True}}):
            assert_dropped()
        # The reverse-order pair may have been checked by historical backfill
        # or another slot in the meantime. Never spend a second check on it.
        self.b.verification_schedule.mark(self.b1,self.a1)
        assert_dropped()

    def test_independent_measurement_can_contradict_search_hypothesis(self):
        p = self.nominate(self.a1,[self.b1])
        # A prescribed actual verification isolates backend acceptance logic.
        # Prediction is identity in camera coordinates; the verifier instead
        # measures an incompatible .7 m shift. Keep the measurement, never
        # substitute the prediction or count the original hypothesis twice.
        measured = pose(.7)
        result = dict(ok=True,reason='rgbd_verified',T_target_source=measured,
                      translation_sigma=.04,rotation_sigma=.04)
        with patch('collab_backend.verify_rgbd',return_value=result):
            self.assertTrue(self.b._check_candidate(p,'independent_overlap_search'))
        edge = self.b.constraints[p['id']]
        np.testing.assert_allclose(edge['T_targetlocal_sourcelocal'],
            self.b1['T_local_camera'] @ measured @ np.linalg.inv(self.a1['T_local_camera']))
        self.assertEqual(edge['corroboration_check']['disagree'],1)
        self.assertFalse(self.edge['active'])
        self.assertFalse(edge['active'])
        self.assertEqual(edge['corroborations'],1)


if __name__ == '__main__':
    unittest.main()

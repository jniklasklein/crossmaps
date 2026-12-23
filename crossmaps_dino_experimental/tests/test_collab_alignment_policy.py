"""Exercise opt-in alignment policies through live keyframe admission and restore."""
import tempfile
import unittest
from unittest.mock import patch

from collab_alignment_policy import RESEARCH_MODES, history
from collab_backend import Backend
from collab_retrieval import pair_key
from test_collab_backend import observation


def failed_verifier():
    return patch('collab_backend.verify_rgbd', return_value=dict(
        ok=False, reason='insufficient_geometric_inliers', inliers=0))


class AlignmentPolicyTests(unittest.TestCase):
    def test_default_and_geometry_keep_existing_scheduler_and_idle_backfill(self):
        with self.assertRaisesRegex(ValueError, 'retrieval_mode'):
            Backend(dict(retrieval_mode='garbage'))
        for config in ({}, dict(retrieval_mode='geometry')):
            with self.subTest(config=config), failed_verifier() as verify:
                backend = Backend(dict(config, verifications_per_keyframe=1))
                self.assertEqual(backend.config['retrieval_mode'], config.get('retrieval_mode', 'multicue'))
                with patch.object(backend.alignment_policy, 'nominate') as nominate:
                    backend.ingest(observation('A'))
                    backend.ingest(observation('A', 2))
                    backend.ingest(observation('B'))
                    self.assertEqual(verify.call_count, 1)
                    self.assertTrue(backend.backfill_one())
                    self.assertEqual(verify.call_count, 2)
                    nominate.assert_not_called()

    def test_each_policy_spends_only_its_live_budget_and_never_accepts_on_score(self):
        for mode in RESEARCH_MODES:
            with self.subTest(mode=mode), failed_verifier() as verify:
                backend = Backend(dict(retrieval_mode=mode, candidate_top_k=1,
                                       verifications_per_keyframe=2, shadow_mode=False))
                for seq in range(1, 4):
                    backend.ingest(observation('A', seq))
                verify.assert_not_called()
                backend.ingest(observation('B'))
                self.assertFalse(backend.backfill_one())
                self.assertEqual(verify.call_count, 2)
                pairs = {pair_key(c.args[0]['id'], c.args[1]['id']) for c in verify.call_args_list}
                self.assertEqual(len(pairs), 2)
                self.assertEqual(backend.verification_schedule.checked, pairs)
                self.assertFalse(any(c['kind'] == 'loop' for c in backend.constraints.values()))
                for card in backend.candidates.values():
                    self.assertEqual(card['proposal_basis'], mode)
                    self.assertEqual(card['verification_basis'], mode)
                    self.assertEqual(card['state'], 'rejected')
                    self.assertEqual(set(card['cues']), {mode})

    def test_zero_budget_retains_proposals_but_cannot_check_even_when_idle(self):
        backend = Backend(dict(retrieval_mode='graph', verifications_per_keyframe=0))
        with failed_verifier() as verify:
            backend.ingest(observation('A'))
            backend.ingest(observation('B'))
            self.assertEqual([c['state'] for c in backend.candidates.values()], ['proposed'])
            self.assertFalse(backend.backfill_one())
            verify.assert_not_called()

    def test_second_slot_preserves_execution_order_and_fills_other_slots_without_duplicates(self):
        for mode in ('hybrid-diverse', 'hybrid-discriminate'):
            with self.subTest(mode=mode), failed_verifier() as verify:
                backend = Backend(dict(retrieval_mode=mode, candidate_top_k=6, verifications_per_keyframe=5))
                for seq in range(1, 7):
                    backend.ingest(observation('A', seq))
                ids = list(backend.keyframes)
                ranking = [(fid, 1. / (i + 1)) for i, fid in enumerate(ids)]
                with patch.object(backend.alignment_policy, 'rank', return_value=ranking), \
                        patch('collab_discriminating_views.select_pair', return_value=ids[3]) as choose:
                    backend.ingest(observation('B'))
                self.assertEqual(choose.call_args.args[3], mode.split('-')[1])
                self.assertEqual([c.args[1]['id'] for c in verify.call_args_list],
                                 [ids[0], ids[3], ids[1], ids[2], ids[4]])
                self.assertFalse(backend.backfill_one())

    def test_missing_objects_allow_content_fallback_only_for_hybrid(self):
        for mode in ('segments', 'objects', 'graph', 'hybrid'):
            with self.subTest(mode=mode), failed_verifier() as verify:
                backend = Backend(dict(retrieval_mode=mode))
                backend.ingest(observation('A'))
                backend.ingest(dict(observation('B'), surfaces=[]))
                self.assertEqual(verify.call_count, int(mode == 'hybrid'))
                self.assertEqual(len(backend.candidates), verify.call_count)

    def test_retired_query_and_targets_and_other_encoder_cannot_spend_budget(self):
        backend = Backend(dict(retrieval_mode='hybrid', verifications_per_keyframe=5))
        with failed_verifier() as verify:
            backend.ingest(observation('A'))
            retired = next(iter(backend.keyframes.values()))
            backend.ingest(observation('A', session='restart'))
            backend.ingest(observation('C', feature_space='other-encoder'))
            backend.ingest(observation('B'))
            backend._retrieve(retired)
            verify.assert_called_once()
            self.assertEqual(verify.call_args.args[1]['source_id'], backend.robots['A'])
            self.assertNotIn(retired['source_id'], {sid for sid, _ in backend.alignment_policy.banks})

    def test_real_geometry_shadow_rejection_and_index_reconstruction_after_restore(self):
        with tempfile.TemporaryDirectory() as folder:
            backend = Backend(dict(retrieval_mode='graph'), folder)
            backend.ingest(observation('A'))
            backend.ingest(observation('B'))
            edge = next(c for c in backend.constraints.values() if c['kind'] == 'loop')
            self.assertEqual(edge['state'], 'verified')
            self.assertFalse(edge['active'])
            source, peer = backend.robots['A'], backend.robots['B']
            q, t, _ = next(history(backend, source, peer))
            self.assertEqual((q['robot_id'], t['robot_id']), ('A', 'B'))
            backend.command(dict(action='reject_constraint', id=edge['id']))
            reopened = Backend(store_dir=folder)
            self.assertEqual(reopened.config['retrieval_mode'], 'graph')
            self.assertEqual(list(history(reopened, source, peer)), [])
            with failed_verifier() as verify:
                for frame in reopened.keyframes.values():
                    reopened._retrieve(frame)
                verify.assert_not_called()
                reopened.ingest(observation('B', 2))
                verify.assert_called_once()
                self.assertEqual(verify.call_args.args[1]['id'], q['id'])
                self.assertEqual(reopened.constraints[edge['id']]['state'], 'rejected')

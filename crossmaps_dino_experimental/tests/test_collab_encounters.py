import unittest
from unittest.mock import patch
import numpy as np

from collab_backend import Backend, DEFAULTS
from collab_encounters import certificate, corrected_seed, recovery_certificate, _retry
from test_collab_rendezvous_registration import fixture, translation


def drive(*, planar=False):
    b,_=fixture((0.,)*5,planar=planar)
    b.reference_session='A'
    b.sessions={r:dict(keyframe_ids=[f'{r}{i}' for i in range(5)]) for r in ('A','B')}
    b.config=dict(DEFAULTS,encounter_local_constraints=True,shadow_mode=False)
    for r in b.sessions:
        for i,v in enumerate((0,.25,2.,4.,4.25)):
            # Sources agree early; after travel B's individual wheel track is
            # half a metre long. Every optical measurement is still exact.
            b.keyframes[f'{r}{i}']['T_local_camera']=translation(v+(.5 if r=='B' and i>=3 else 0))
    for i,e in enumerate(b.constraints.values()):
        e.update(state='accepted' if i<2 else 'verified',active=i<2,corroborations=2 if i<2 else 1)
    return b


class EncounterTest(unittest.TestCase):
    def test_default_off_bool_only(self):
        self.assertFalse(Backend().config['encounter_local_constraints'])
        with self.assertRaises(ValueError): Backend(dict(encounter_local_constraints=1))
        with self.assertRaises(ValueError): Backend(dict(encounter_strict_retry=True))

    def test_independent_later_site_can_correct_the_local_trajectory(self):
        b=drive()
        got=certificate(b,b.constraints['4'],b.constraints)
        self.assertEqual(got,('3','4'))
        for k in got:
            b.constraints[k].update(active=True,encounter_witnesses=list(got))
        seed=corrected_seed(b,b.constraints)
        for key in ('0','1','3','4'):
            np.testing.assert_allclose(seed['A'+key],seed['B'+key],atol=1e-8)
        # A seed, not a forward-overwrite or a new guessed measurement.
        self.assertAlmostEqual(b.keyframes['B3']['T_local_camera'][0,3],4.5)
        self.assertTrue(1.5<seed['B2'][0,3]<2.)
        self.assertEqual(len(b.constraints),5)

    def test_require_two_fresh_pairs_and_contrasting_inputs(self):
        for condition in ('shared_a_frame','weak_fit','missing','rejected','parked','different_paint','plane'):
            b=drive(planar=condition=='plane')
            other,cur=b.constraints['3'],b.constraints['4']
            if condition=='shared_a_frame': other['target_frame']='A4'
            elif condition=='weak_fit': cur['verification_quality']['inliers']=6
            elif condition=='missing': b.constraints.pop('3')
            elif condition=='rejected': other.update(state='rejected',operator_decision=True)
            elif condition=='parked': b._distinct_views=lambda *_:False
            elif condition=='different_paint': b.keyframes['B4']['rgb'][:]=0
            self.assertFalse(certificate(b,cur,b.constraints),condition)

    def test_same_or_one_sided_lookalike_is_not_independent_site(self):
        for robots in [('B',),('A','B')]:
            b=drive()
            for r in robots:
                for i in (3,4):
                    b.keyframes[f'{r}{i}']['T_local_camera']=translation(.3*(i-3))
            self.assertFalse(certificate(b,b.constraints['4'],b.constraints))

    def test_large_jump_or_no_motion_history_abstains(self):
        b=drive()
        for i in (3,4): b.keyframes[f'B{i}']['T_local_camera'][0,3]+=9.
        self.assertFalse(certificate(b,b.constraints['4'],b.constraints))

    def test_pin_or_missing_partner_never_reseeds(self):
        b=drive()
        for k in ('3','4'): b.constraints[k].update(active=True,encounter_witnesses=['3','4'])
        b.constraints['3']['active']=False
        self.assertFalse(corrected_seed(b,b.constraints))
        b.constraints['3']['active']=True
        b._revision_pin.return_value='operator'
        self.assertFalse(corrected_seed(b,b.constraints))

    def test_suspension_recovers_only_on_independent_fresh_optical_pairs_at_both_sites(self):
        for condition in ('ok','history','one_old_only','old_plane','old_rejected',
                          'reverse_veto','missing_new_peer','shadow','pin','same_site'):
            b=drive()
            for idx in ('0','1'):
                b.constraints[idx].update(active=False,state='conflicting',reason='superseded_by_alignment_revision')
            s=dict(edges=['0','1'],watermark={'A':12_000_000_000,'B':12_000_000_000})
            if condition=='history': s['watermark']['A']=b.keyframes['A4']['stamp_ns']
            elif condition=='one_old_only': s['edges'].pop()
            elif condition=='old_plane':
                for k in ('A0','B0','A1','B1'): b.keyframes[k]['depth'][:]=2.
            elif condition=='old_rejected': b.constraints['1'].update(operator_decision=True,state='rejected')
            elif condition=='reverse_veto':
                b.constraints['rev']=dict(b.constraints['3'],id='rev',target_frame='B3',source_frame='A3',
                                          operator_decision=True,state='rejected')
            elif condition=='missing_new_peer': b.constraints.pop('3')
            elif condition=='shadow': b.config['shadow_mode']=True
            elif condition=='pin': b._revision_pin.return_value='operator'
            elif condition=='same_site':
                for k in ('A3','A4'): b.keyframes[k]['T_local_camera']=translation(.1)
            result=recovery_certificate(b,b.constraints['4'],b.constraints,s)
            self.assertEqual(bool(result),condition=='ok',condition)
            if result: self.assertEqual(set(result[0]+result[1]),{'0','1','3','4'})

    def test_owner_reactivates_only_measured_witnesses_and_rejects_dependents(self):
        seed=drive()
        b=Backend(dict(encounter_local_constraints=True,shadow_mode=False))
        for field in ('keyframes','reference_session','sessions','robots','constraints','_distinct_views'):
            setattr(b,field,getattr(seed,field))
        for k in ('0','1'):
            b.constraints[k].update(active=False,state='conflicting',reason='superseded_by_alignment_revision')
        b._revision_pairs['A:B']=dict(hold=True,suspended_encounter=dict(edges=['0','1'],
                                      watermark={'A':12_000_000_000,'B':12_000_000_000}))
        self.assertTrue(b._reconsider_alignment(b.constraints['4']))
        self.assertFalse(b._revision_pairs['A:B']['hold'])
        self.assertEqual({k for k,e in b.constraints.items() if e['active']},{'0','1','3','4'})
        # Rejecting one operand also retracts dependent automatic factors,
        # without removing optical diagnostics or rejecting unrelated sources.
        with patch.object(b,'_optimize'),patch.object(b,'_update_entities'):
            b.command(dict(action='reject_constraint',id='3'))
        self.assertFalse(any(e['active'] for e in b.constraints.values()))
        self.assertEqual(b.constraints['3']['state'],'rejected')
        self.assertTrue(all(b.constraints[k]['state']=='verified' for k in ('0','1','4')))

    def test_stricter_recheck_must_be_independent_and_agree_with_original_optical_pose(self):
        for condition in ('ok','off','new_pose','same_matcher','no_native_match','bad_native_support'):
            b=drive(); b.config['encounter_strict_retry']=condition!='off'
            e=b.constraints['4']; q=e['verification_quality']; e['matcher']='orb_ratio'
            original=e['T_targetcamera_sourcecamera'].copy()
            second=dict(q,ok=True,T_target_source=translation(.06 if condition=='new_pose' else .001),
                        matcher=e['matcher'] if condition=='same_matcher' else 'grid_rootsift_akaze_mutual',
                        reason='rgbd_verified')
            q['inliers']=16
            if condition=='no_native_match': e['state']='rejected'
            if condition=='bad_native_support': q['image_cells']=1
            with patch('collab_encounters.verify_rgbd',return_value=second) as again:
                got=certificate(b,e,b.constraints)
                self.assertEqual(bool(got),condition=='ok',condition)
                self.assertEqual(again.call_count,int(condition in ('ok','new_pose','same_matcher')))
                if again.called: self.assertEqual(again.call_args.kwargs['min_inliers'],24)
            self.assertEqual(q['inliers'],16)
            np.testing.assert_array_equal(e['T_targetcamera_sourcecamera'],original)

    def test_retry_budget_counts_failures_and_survives_backfill_in_same_epoch(self):
        b=drive(); b.config['encounter_strict_retry']=True
        edge=b.constraints['4']
        edge.update(matcher='orb');edge['verification_quality']['inliers']=15
        nxt=dict(edge,id='other');b.constraints[nxt['id']]=nxt
        nope=dict(ok=False,matcher='grid_rootsift_akaze_mutual',reason='insufficient_geometric_inliers')
        with patch('collab_encounters.verify_rgbd',return_value=nope) as again:
            _retry(b,edge,b.constraints);_retry(b,edge,b.constraints);_retry(b,nxt,b.constraints)
            self.assertEqual(again.call_count,1)
            edge['encounter_strict_retry']['epoch']=['older','older']
            _retry(b,nxt,b.constraints)
            self.assertEqual(again.call_count,2)
            nxt['encounter_strict_retry']['epoch']=['older','older']
            third=dict(edge,id='third'); third.pop('encounter_strict_retry');b.constraints['third']=third
            _retry(b,third,b.constraints)
            self.assertEqual(again.call_count,2)
            # A far-away (non-nearby) encounter also cannot escape the
            # session budget; failed historical checks count precisely once.
            b.keyframes['A4']['T_local_camera']=translation(10.)
            historical={f'past{i}':dict(b.constraints['0'],encounter_strict_retry={'epoch':['old','old']})
                        for i in range(12)}
            _retry(b,third,historical)
            self.assertEqual(again.call_count,2)

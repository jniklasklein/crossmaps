"""Local scene checks use independent image/depth pixels, never object IDs."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import cv2
import numpy as np

from collab_rendezvous_registration import RendezvousRegistration


def translation(x):
    t = np.eye(4)
    t[0, 3] = x
    return t


def fixture(measurements=(0., 0., 0.), *, planar=False, periodic=False):
    # A textured wall and nearer lower foreground. Each rover has seen the same
    # views; A's *estimate* is shifted 8 cm to one side of the texture.
    # Repeating bands 16 cm apart are deliberate: two compelling,
    # incompatible correction families can be manufactured in the same scene.
    k = np.array([[200., 0, 120], [0, 200., 72], [0, 0, 1.]])
    y, x = np.mgrid[:144, :240]
    depth = np.full(y.shape, 2., np.float32)
    if not planar: depth[y>64] = 1.
    frames, edges, poses = {}, {}, {}
    for i, measured in enumerate(measurements):
        cx = i * .12
        wx=(x-k[0,2])*depth/k[0,0]+cx
        phase=2*np.pi*(wx/.16+y/47.)
        tint=np.sin(phase if periodic else 22*wx+8*wx**2+y/39.)
        rgb=np.stack((127+110*np.cos(phase),127+98*tint,127+86*np.sin(phase)),axis=2).astype(np.uint8)
        for r in ('A', 'B'):
            fid = f'{r}{i}'
            poses[fid] = translation(cx + (.08 if r == 'A' else 0))
            frames[fid] = dict(id=fid, robot_id=r, source_id=r, submap_id=r,
                               stamp_ns=i * 4_000_000_000, T_local_camera=translation(cx),
                               T_submap_camera=poses[fid].copy(), K=k, depth=depth.copy(), rgb=rgb.copy())
        reverse = bool(i % 2)
        s, t = ('B', 'A') if reverse else ('A', 'B')
        edges[str(i)] = dict(id=str(i), source_frame=f'{s}{i}', target_frame=f'{t}{i}',
                             source_session=s, target_session=t, state='conflicting', active=False,
                             kind='loop', reason='disagrees_with_accepted_alignment', provenance='rgbd_verified',
                             T_targetcamera_sourcecamera=translation(-measured if reverse else measured),
                             verification_quality=dict(inliers=40, rmse=.022, image_cells=7, target_image_cells=6,
                                                       overlap_source=.7, overlap_target=.8))
    b = SimpleNamespace(config={'shadow_mode': False}, keyframes=frames, constraints=edges,
                        robots={'A': 'A', 'B': 'B'}, submaps={s: dict(aligned=True, T_world_submap=np.eye(4))
                                                               for s in ('A', 'B')}, _revision_pairs={},
                        _revision_key=lambda pair: ':'.join(sorted(pair)), _revision_pin=Mock(return_value=None),
                        _distinct_views=lambda a, b: np.linalg.norm(a['T_local_camera'] - b['T_local_camera']) > .1)
    return b, poses


class TestRegistration(unittest.TestCase):
    def test_distinct_spread_grid_witnesses_restore_both_frame_directions(self):
        b, poses = fixture()
        reg = RendezvousRegistration(b, poses)
        self.assertEqual(reg.validated_edges(), ('0', '1', '2'))
        np.testing.assert_allclose(reg.correction('A1','B1'), translation(-.08))
        np.testing.assert_allclose(reg.correction('B1','A1'), translation(.08))
        self.assertEqual(b._revision_pin.call_count, 1)  # one graph walk per session pair
        self.assertTrue(all(not row['active'] for row in b.constraints.values()))

    def test_explicit_empty_or_missing_anchored_poses_never_fall_back_to_stale_submaps(self):
        b, poses = fixture()
        self.assertTrue(RendezvousRegistration(b).validated_edges())
        for only in ({}, {'A0': poses['A0'], 'B0': poses['B0']},
                     {f: translation(i*.12) for i in range(3) for f in (f'A{i}',f'B{i}')}):
            self.assertFalse(RendezvousRegistration(b, only).validated_edges())

    def test_same_capture_nearly_stationary_and_photo_absent_abstain(self):
        for condition in ('stamp', 'static', 'uniform', 'empty_depth', 'outlier'):
            b, poses = fixture()
            for f in b.keyframes.values():
                if condition == 'stamp' and f['robot_id'] == 'B': f['stamp_ns'] = 0
                if condition == 'static': f['T_local_camera'] = np.eye(4)
                if condition == 'uniform': f['rgb'][:] = 100
                if condition == 'empty_depth': f['depth'][:] = np.nan
                if condition == 'outlier' and f['robot_id'] == 'A': poses[f['id']] = translation(5.)
            self.assertFalse(RendezvousRegistration(b, poses).validated_edges(), condition)

    def test_manual_veto_shadow_hold_and_withdrawal_fail_closed(self):
        for condition in ('operator', 'reverse_veto', 'pin', 'shadow', 'hold', 'superseded', 'stale_session'):
            b, poses = fixture((0., 0.))
            if condition == 'operator': b.constraints['0']['operator_decision'] = True
            if condition == 'reverse_veto':
                b.constraints['veto']=dict(b.constraints['0'],id='veto',source_frame='B0',
                                           target_frame='A0',operator_decision=True,state='rejected')
            if condition == 'pin': b._revision_pin.return_value = 'operator_pinned_alignment'
            if condition == 'shadow': b.config['shadow_mode'] = True
            if condition == 'hold': b._revision_pairs['A:B'] = dict(hold=True)
            if condition == 'superseded': b.constraints['1']['reason'] = 'superseded_by_alignment_revision'
            if condition == 'stale_session': b.robots['A'] = 'other'
            reg = RendezvousRegistration(b, poses)
            self.assertFalse(reg.validated_edges(), condition)
            self.assertIsNone(reg.correction('A0','B0'), condition)

    def test_locally_conflicting_families_both_vetoed_even_if_both_look_real(self):
        b, poses = fixture((0., 0., .16, .16), periodic=True)
        # Move incumbent away from the exact symmetry point; the individual
        # mirror check alone cannot detect both real local optima here.
        for f in poses:
            if f.startswith('A'):poses[f][0,3]-=.025
        for start in (0, 2):
            with patch.object(b, 'constraints', {str(i):b.constraints[str(i)] for i in (start, start+1)}):
                self.assertEqual(len(RendezvousRegistration(b, poses).validated_edges()), 2)
        self.assertFalse(RendezvousRegistration(b, poses).validated_edges())
        # Two places/times with genuinely different drift aren't in conflict.
        for f in ('A2', 'B2', 'A3', 'B3'):
            b.keyframes[f]['stamp_ns'] += 100_000_000_000
        self.assertEqual(len(RendezvousRegistration(b, poses).validated_edges()), 4)

    def test_planar_alias_and_nearby_biased_measurements_are_not_verified(self):
        b, poses = fixture(planar=True)  # Even richly painted, a lone plane is insufficient.
        self.assertFalse(RendezvousRegistration(b,poses).validated_edges())
        b, poses = fixture((.16,.16,.16), planar=True, periodic=True)
        self.assertFalse(RendezvousRegistration(b,poses).validated_edges())
        b, poses = fixture((.16,.16,.16), planar=False, periodic=True)
        self.assertFalse(RendezvousRegistration(b,poses).validated_edges())
        for offset in (-.075,-.04,.04):
            b, poses = fixture((offset,offset,offset))
            self.assertFalse(RendezvousRegistration(b,poses).validated_edges())

    def test_consistent_roll_bias_does_not_pass_even_if_position_improves(self):
        for axis in np.eye(3):
            b, poses = fixture()
            for edge in b.constraints.values():
                sign = 1 if edge['source_session'] == 'A' else -1
                edge['T_targetcamera_sourcecamera'][:3,:3] = cv2.Rodrigues(sign*axis*np.deg2rad(2.))[0]
            self.assertFalse(RendezvousRegistration(b,poses).validated_edges())

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import cv2
import numpy as np

from collab_backend import Backend


def observation(name, seq=1):
    # Camera-space points at distinct pixels; BGR intentionally asymmetric.
    support = np.array([[-.3, 0., 1.], [-.22, .1, 1.], [-.35, -.1, 1.]], dtype='f')
    w, h = 120, 80
    image = np.full((h, w, 3), (160, 40, 20), dtype='u1')
    k = np.array([[100., 0, 60.], [0, 100., 40.], [0., 0., 1.]])
    pose = np.eye(4)
    pose[0, 3] = 3.  # Projecting optimized world geometry here would miss the object entirely.
    def surface(entity, local, points):
        return dict(entity_id=entity, local_id=local, quality=.8, points_camera=points,
                    dino=np.array([1., 0.]), clip=np.array([1., 0.]))
    return dict(robot_id=name, session_id="session_"+name, seq=seq, stamp_ns=seq*10**10,
                rgb_stamp_ns=seq*10**10 + 31, T_local_camera=pose, K=k, rgb=image,
                depth=np.ones((h, w), dtype='f'), points_camera=support,
                surfaces=[surface('bin','panel',support), surface('other','leaf',-support * [1, 1, -1])])


def prepared(store=None):
    b = Backend(dict(shadow_mode=False, verifications_per_keyframe=0), store)
    for name in ['A', 'B']:
        for seq in (1, 2):
            b.ingest(observation(name, seq))
    b.command(dict(action='anchor', robot_id='B', reference_robot_id='A', T_reference_local=np.eye(4)))
    for k in b.entity_links:
        if {m['local_id'] for m in b.identity_inspection(k)['members']} == {'bin'}:
            return b, k
    raise AssertionError("Expected cross-rover bin proposal")


class IdentityInspectorTests(unittest.TestCase):
    def test_suspended_inspector_shows_this_solves_blocker_not_last_witness_score(self):
        b,k=prepared()
        reason="A competing identity link owns this endpoint."
        b.entity_links[k].update(alignment_valid=True,compatible_current=False,reason=reason)
        detail=b.identity_inspection(k)
        self.assertIn(reason,detail['blocking_reasons'])
        self.assertEqual(detail['evidence_scope'],'last_compatible')
        b.entity_links[k].update(alignment_valid=False)
        self.assertNotIn(reason,b.identity_inspection(k)['blocking_reasons'])

    def test_sparse_current_surface_support_gains_and_loses_peer_views(self):
        b,k=prepared()
        self.assertIsNone(b.identity_inspection(k)['current_boundary'])
        b.command(dict(action='accept_entity_link',id=k))
        baseline=b.identity_inspection(k)['current_boundary']
        self.assertIsNotNone(baseline)
        self.assertGreater(baseline['cells'],0)
        self.assertEqual(baseline['tentative'],baseline['cells'])  # two co-located rovers
        for f in b.keyframes.values():
            if f['robot_id']=='B':
                f['T_submap_camera']=f['T_submap_camera'].copy()
                f['T_submap_camera'][0,3]+=.25
                for s in f['surfaces']:
                    s['points_camera']=s['points_camera'].copy()
                    s['points_camera'][:,0]-=.25  # same measured hits from another camera center
        rev=b.revision; gained=b.identity_inspection(k)['current_boundary']
        self.assertGreater(gained['bilateral'],0);self.assertEqual(b.revision,rev)
        self.assertEqual(gained['cells'],gained['corroborated']+gained['tentative']+gained['disputed'])
        self.assertEqual(gained['coverage']['B']['owner_points_sampled'],6)
        self.assertEqual(gained['coverage']['A']['scanned'],2)
        for f in b.keyframes.values():
            if f['robot_id']=='B':f['T_submap_camera'][1,3]+=.5
        self.assertEqual(b.identity_inspection(k)['current_boundary']['corroborated'],0)
        b.command(dict(action='unlink_entities',id=k))
        self.assertIsNone(b.identity_inspection(k)['current_boundary'])

    def test_conflicting_confirmed_neighbor_never_receives_the_target_id(self):
        b,k=prepared()
        other=next(key for key in b.entity_links if key!=k and
                   {m['local_id'] for m in b.identity_inspection(key)['members']}=={'other'})
        for link in (k,other):b.command(dict(action='accept_entity_link',id=link))
        for f in b.keyframes.values():
            # Deliberate spatial alias of two still-distinct current identities.
            xyz=np.array([[.014,.011,1.014],[.104,.011,1.014],[.154,.011,1.014]])
            if f['robot_id']=='B':
                f['T_submap_camera']=f['T_submap_camera'].copy()
                f['T_submap_camera'][0,3]+=.25
                xyz[:,0]-=.25
            for s in f['surfaces']:s['points_camera']=xyz.copy()
        state=b.identity_inspection(k)['current_boundary']
        self.assertEqual(state['disputed'],3);self.assertEqual(state['corroborated'],0)
        self.assertEqual({p[3] for p in state['geometry']['points']},{3})
        self.assertEqual(len(state['geometry']['points']),state['cells'])
        expected={(3.+x,.011,1.014) for x in (.014,.104,.154)}
        np.testing.assert_allclose(sorted(p[:3] for p in state['geometry']['points']), sorted(expected), atol=1.e-6)
        self.assertTrue(b.identity_inspection(other)['merged'])
        b.command(dict(action='clear_anchor',robot_id='B'))
        self.assertIsNone(b.identity_inspection(k)['current_boundary'])

    def test_sparse_boundary_strict_bounds_and_not_a_status_computation(self):
        from unittest.mock import patch
        from collab_inspector_boundary import POINTS, SCAN, VIEWS
        b,k=prepared()
        b.command(dict(action='accept_entity_link',id=k))
        with patch('collab_identity_inspector.inspect_boundary',side_effect=AssertionError('hot path')):
            b.snapshot()
        # Long repeated capture stream. Large geometry already in the store;
        # the inspector samples bounded indices before copying any raw array.
        for f in list(b.keyframes.values()):
            if f['seq']!=1:continue
            ids=b.sessions[f['source_id']]['keyframe_ids']
            samples=np.repeat(f['surfaces'][0]['points_camera'],2000,axis=0)
            s=dict(f['surfaces'][0],points_camera=samples)
            for seq in range(3,95):
                fid=f['id']+'_'+str(seq)
                b.keyframes[fid]=dict(f,id=fid,seq=seq,surfaces=[s])
                ids.append(fid)
        r=b.identity_inspection(k)['current_boundary']
        for c in r['coverage'].values():
            self.assertEqual(c['retained'],94); self.assertLessEqual(c['scanned'],SCAN)
            self.assertLessEqual(c['selected'],VIEWS)
            self.assertLessEqual(c['owner_points_sampled'],VIEWS*POINTS)
            self.assertGreater(c['owner_points_available'],c['owner_points_sampled'])

    def test_capped_geometry_exports_one_real_return_per_cell_and_keeps_rare_states(self):
        from collab_inspector_boundary import _geometry, EXPORT_POINTS
        states=[[(i*.04+.011,.016,1.001) for i in range(900)],[],[(.15,.23,1.5)],[(.13,.26,1.06)]]
        geom=_geometry(states)
        self.assertEqual(geom['units'],'m'); self.assertEqual(geom['frame'],'shared_world')
        self.assertEqual(len(geom['points']),EXPORT_POINTS)
        self.assertEqual({p[3] for p in geom['points']},{0,2,3})
        self.assertEqual(_geometry([[],[],[],[]])['points'],[])

    def test_capture_mask_votes_round_trip_only_for_retained_local_segments(self):
        with tempfile.TemporaryDirectory() as dirname:
            b = Backend(dict(verifications_per_keyframe=0), Path(dirname))
            obs = observation('A')
            obs['part_mask_pairs'] = [
                dict(local_ids=['panel','leaf'], joint=True, separate=False),
                dict(local_ids=['leaf','panel'], joint=False, separate=True),
                dict(local_ids=['missing','panel'], joint=True), dict(local_ids=['panel','panel'],joint=True),
            ]
            b.ingest(obs)
            replay = Backend.replay(Path(dirname))
            saved = next(iter(replay.keyframes.values()))['part_mask_pairs']
            self.assertEqual(saved, [dict(local_ids=['leaf','panel'], joint=True, separate=True)])
            self.assertEqual([s['entity_id'] for s in next(iter(replay.keyframes.values()))['surfaces']], ['bin','other'])

    def test_exact_pairs_preserve_member_order_and_decision_time_surfaces(self):
        b, k = prepared()
        m, n = b.identity_inspection(k)['members']
        pairs = b.identity_inspection(k)['capture_examples']
        self.assertTrue(pairs)
        for row in pairs:
            fa, fb = row['frames']
            self.assertEqual([b.keyframes[f]['robot_id'] for f in (fa, fb)], [m['robot_id'], n['robot_id']])
            self.assertAlmostEqual(row['dino'], 1.)
            self.assertAlmostEqual(row['fine_overlap'], 1.)
        fid = pairs[0]['frames'][0]
        # Later local identity changes must not replace the decision's pixels.
        b.keyframes[fid]['surfaces'][0]['entity_id'] = 'new-id'
        b.keyframes[fid]['surfaces'][1]['entity_id'] = m['local_id']
        ref = next(v for v in b.identity_inspection(k)['members'][0]['views'] if v['frame_id'] == fid)
        self.assertEqual(ref['surface_ids'], ['panel'])
        b.entity_links[k].pop('capture_examples')
        b.entity_links[k].pop('witness_surfaces')
        self.assertEqual(b.identity_inspection(k)['capture_examples'], [])
        ref = next(v for v in b.identity_inspection(k)['members'][0]['views'] if v['frame_id'] == fid)
        self.assertEqual(ref['surface_ids'], ['leaf'])

    def test_explains_actual_stationary_witnesses_and_uses_rgb_stamp(self):
        b, k = prepared()
        record = b.identity_inspection(k)
        json.dumps(record, allow_nan=False)
        self.assertEqual(record['evidence_scope'], 'current')
        self.assertFalse(record['merged'])
        self.assertEqual(record['dino'], 1.)
        self.assertEqual(record['overlap'], 1.)
        self.assertEqual(len(record['blocking_reasons']), 2)
        for member in record['members']:
            self.assertFalse(member['distinct_views'])
            self.assertIsNone(member['distinct_pair'])
            self.assertEqual([v['seq'] for v in member['views']], [2, 1])
            self.assertEqual(member['views'][0]['stamp_ns'], '20000000031')
            self.assertEqual(member['views'][0]['surface_ids'], ['panel'])
            self.assertEqual(member['views'][0]['projected_points'], 3)
        self.assertIsNone(b.identity_inspection('missing'))

    def test_jpeg_is_camera_local_sparse_and_link_scoped(self):
        b, k = prepared()
        a, other = b.identity_inspection(k)['members']
        frame = a['views'][0]['frame_id']
        before = b.keyframes[frame]['rgb'].copy()
        jpg = b.identity_evidence_image(k, a['id'], frame)
        image = cv2.imdecode(np.frombuffer(jpg, 'u1'), cv2.IMREAD_COLOR)
        self.assertEqual(image.shape, before.shape)
        # Left bin gets a yellow marker, not its mirror or the gap between points.
        self.assertGreater(image[40,30,1], 190)
        for p in [(40,90), (39,42), (12,10)]:
            # JPEG chroma subsampling can perturb a nearby unpainted pixel.
            np.testing.assert_allclose(image[p], before[p], atol=14)
        np.testing.assert_array_equal(b.keyframes[frame]['rgb'], before)
        self.assertIsNone(b.identity_evidence_image(k, other['id'], frame))
        self.assertIsNone(b.identity_evidence_image(k, a['id'], 'unrelated'))
        self.assertIsNone(b.identity_evidence_image('unknown', a['id'], frame))

    def test_historical_and_accepted_decisions_not_current_scores(self):
        b, k = prepared()
        b.command(dict(action='accept_entity_link', id=k))
        linked = b.identity_inspection(k)
        self.assertTrue(linked['merged'])
        self.assertTrue(linked['operator_decision'])
        self.assertFalse(linked['blocking_reasons'])
        b.command(dict(action='clear_anchor', robot_id='B'))
        suspended = b.identity_inspection(k)
        self.assertFalse(suspended['merged'])
        self.assertTrue(suspended['active'])  # Decision retained, not applied.
        self.assertIsNone(suspended['compatible_current'])
        self.assertEqual(suspended['evidence_scope'], 'last_compatible')
        self.assertTrue(all(m['views'] for m in suspended['members']))
        self.assertTrue(suspended['blocking_reasons'])

    def test_offscreen_support_is_not_clamped_to_image_border(self):
        b, k = prepared()
        m = b.identity_inspection(k)['members'][0]
        fid = m['views'][0]['frame_id']
        surf = next(s for s in b.keyframes[fid]['surfaces'] if s['entity_id'] == m['local_id'])
        # One sample behind the camera, two projecting outside the original RGB.
        surf['points_camera'] = np.array([[0., 0., -1.], [2., 0., 1.], [0., -2., 1.]])
        same_member = next(i for i in b.identity_inspection(k)['members'] if i['id'] == m['id'])
        self.assertEqual(same_member['views'][0]['projected_points'], 0)
        self.assertIsNone(b.identity_evidence_image(k, m['id'], fid))

    def test_replay_uses_existing_format_without_modifying_recording(self):
        with tempfile.TemporaryDirectory() as dirname:
            path = Path(dirname)
            _, k = prepared(path)
            def hashes():
                return {p.name: hashlib.sha256(p.read_bytes()).digest() for p in path.iterdir()}
            before = hashes()
            replay = Backend.replay(path)
            meta = replay.identity_inspection(k)
            m = meta['members'][0]
            rev = replay.revision
            self.assertIsNotNone(replay.identity_evidence_image(k, m['id'], m['views'][0]['frame_id']))
            self.assertEqual(rev, replay.revision)
            self.assertEqual(before, hashes())

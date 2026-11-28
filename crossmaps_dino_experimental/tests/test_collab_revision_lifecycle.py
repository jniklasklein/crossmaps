"""Integration: graph, object links, UI, pins and checkpoint share one effective decision."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from collab_backend import Backend
from test_collab_backend import observation, pose


class RevisionLifecycle(unittest.TestCase):
    def setup_graph(self, directory=None):
        b = Backend(dict(shadow_mode=False, verifications_per_keyframe=0), directory)
        for i in range(4):
            for robot in ('A','B'):
                b.ingest(observation(robot, i+1, local_pose=pose(i), texture=20+i))
        self.loop(b, 'original', 0, 0, True)
        b._optimize()
        b._update_entities()
        return b

    def loop(self, b, key, index, offset, active=False):
        left, right = [b.sessions[b.robots[r]] for r in ('A','B')]
        a, z = [b.keyframes[s['keyframe_ids'][index]] for s in (left,right)]
        rel = pose(offset)  # B local <- A local
        cam = np.linalg.inv(z['T_local_camera']) @ rel @ a['T_local_camera']
        coarse = np.linalg.inv(b.submaps[z['submap_id']]['T_local_submap']) @ rel @ b.submaps[a['submap_id']]['T_local_submap']
        e = dict(id=key, source=a['submap_id'], target=z['submap_id'], kind='loop',
                 source_session=a['source_id'],target_session=z['source_id'],source_frame=a['id'],target_frame=z['id'],
                 T_target_source=coarse, T_targetlocal_sourcelocal=rel,T_targetcamera_sourcecamera=cam,
                 translation_sigma=.02, rotation_sigma=.05, state='accepted' if active else 'verified',
                 active=active,corroborations=1)
        b.constraints[key] = e
        return e

    def observe(self, b, key, i, offset=4.):
        b._corroborate(self.loop(b,key,i,offset))
        b._optimize()
        b._update_entities()
        return b.snapshot()

    def test_withdraw_persist_then_switch_without_clobbering_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            b = self.setup_graph(temp)
            initial = set(b.keyframes)
            owner_poses = {k:f['T_local_camera'].copy() for k,f in b.keyframes.items()}
            self.assertTrue(any(len(e['members'])==2 for e in b.snapshot()['global_entities']))
            s = self.observe(b, 'rival1',1)
            self.assertEqual(s['alignment_evidence']['active'],1)
            s = self.observe(b, 'rival2',2)
            self.assertEqual(s['alignment_revision']['status'],'withdrawn')
            self.assertEqual(s['alignment_evidence']['active'],0)
            self.assertFalse(any(len(e['members'])>1 for e in s['global_entities']))
            self.assertFalse(any(r['alignment_state']=='provisional' for r in s['robots']))
            self.assertIn('withheld',[v['status'] for v in s['alignment_evidence']['provisional_diagnostics']])
            s = self.observe(b,'rival3',3)
            self.assertEqual(s['alignment_revision']['reason'],'awaiting_fresh_prediction_check')
            b._persist_state()
            replay = Backend.replay(Path(temp))
            self.assertEqual(replay.snapshot()['alignment_revision'],s['alignment_revision'])
            # Both new captures must postdate the persisted prediction watermark.
            for robot in ('A','B'):
                replay.ingest(observation(robot, 5, local_pose=pose(4), texture=24))
            s = self.observe(replay,'fresh4',4)
            self.assertEqual(s['alignment_revision']['status'],'switched')
            self.assertEqual([e['action'] for e in s['alignment_revision']['history']],['withdraw','switch'])
            self.assertTrue(all(r['aligned'] for r in s['robots']))
            self.assertFalse(replay.constraints['original']['active'])
            self.assertEqual({k for k,e in replay.constraints.items() if e['kind']=='loop' and e['active']},
                             {'rival1','rival2','rival3','fresh4'})
            self.assertTrue(initial <= set(replay.keyframes))
            for k,p in owner_poses.items():
                np.testing.assert_allclose(replay.keyframes[k]['T_local_camera'],p)
            self.assertEqual(Backend.replay(Path(temp)).snapshot()['alignment_revision']['status'],'withdrawn')

    def test_operator_pin_shadow_and_operator_rejection(self):
        for mode in ('anchor','accept','shadow','reject'):
            with self.subTest(mode=mode):
                b=self.setup_graph()
                if mode=='accept':
                    b.command({'action':'accept_constraint','id':'original'})
                elif mode=='anchor':
                    b.command({'action':'anchor','robot_id':'B','reference_robot_id':'A','T_reference_local':pose()})
                elif mode=='reject':
                    self.observe(b,'rival1',1)
                    b.command({'action':'reject_constraint','id':'rival1'})
                else:
                    b.command({'action':'set_shadow_mode','enabled':True})
                for i in range(2 if mode=='reject' else 1, 4):
                    self.observe(b,'rival'+str(i),i)
                if mode=='reject':
                    self.assertFalse(b.constraints['rival1']['active'])
                    self.assertNotEqual(b.snapshot()['alignment_revision']['status'],'switched')
                else:
                    self.assertTrue(b.constraints['original']['active'])
                    self.assertFalse(b.snapshot()['alignment_revision']['history'])
                    if mode!='shadow':
                        self.assertEqual(b.snapshot()['alignment_revision']['status'],'pinned')

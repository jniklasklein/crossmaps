"""A counterfactual full verification is never earned by the ranking alone."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from probes.replay_corroboration import Backend, Replay, grade


def frame(robot,i):
    t=np.eye(4)
    t[0,3]=i
    return dict(robot_id=robot,source_id=robot,id=robot+str(i),submap_id=robot,
                T_local_camera=t,received_monotonic=i,stamp_ns=int(1e9*i),K=np.eye(3),
                feature_space_id="s",geometry_descriptor=np.ones(3),
                _surface_features=dict(dino=None,clip=None),_view_thumbnail=np.full((3,3),i,dtype=float))


class CausalReplay(unittest.TestCase):
    @staticmethod
    def make(visual=False,limit=12):
        def pixels(_):
            return np.ones((36,64,3),np.uint8),np.ones((36,64),np.float32)
        return Replay(Backend().config,pixels,True,limit,visual)

    def test_no_seeds_only_prior_arrivals_and_strict_verifier_budget(self):
        frames=[frame(robot,i) for i in range(6) for robot in ('A','B')]
        arrival={f['id']:i for i,f in enumerate(frames,1)}
        for visual in (False,True):
            replay=self.make(visual,limit=5)
            with patch('collab_backend.verify_rgbd',return_value=dict(ok=False,reason='test')) as verify:
                result=replay.run(frames)
            self.assertEqual(verify.call_count,5)
            self.assertEqual(result['active'],0)
            self.assertFalse(result['verified'])
            self.assertEqual(result['follow_checks'],0)
            for a in replay.attempts:
                self.assertGreaterEqual(a['receipt_index'],max(arrival[a['source']],arrival[a['target']]))

    def test_pose_nomination_still_needs_a_separate_full_geometry_check(self):
        # A known measured edge buys eligibility for a *new check*. It cannot
        # itself supply a second witness, pass through duplicates, or change
        # the verifier's verdict.
        b=self.make()
        for r in ('A','B'):
            fs=[frame(r,i) for i in (1,2)]
            b.sessions[r]=dict(keyframe_ids=[f['id'] for f in fs]);b.robots[r]=r
            b.keyframes.update({f['id']:f for f in fs})
        edge=dict(id='seed',source_frame='A1',target_frame='B1',T_targetlocal_sourcelocal=np.eye(4))
        b.constraints={'seed':edge}
        job=b.witness_job()
        self.assertEqual((job['source'],job['target']),('A2','B2'))
        self.assertNotIn('verification',job)
        b.verification_schedule.mark(b.keyframes['A2'],b.keyframes['B2'])
        next_job=b.witness_job()
        self.assertIsNotNone(next_job)
        self.assertNotEqual((next_job['source'],next_job['target']),('A2','B2'))
        self.assertNotIn('active',edge)

    def test_terminal_mode_keeps_native_solver_and_records_first_promotion_once(self):
        frames=[frame(robot,i) for i in range(3) for robot in ('A','B')]
        b=self.make()
        b.follow=False
        b.through_terminal=True
        # Stub the verifier/corroborator to exercise the replay driver, not
        # the estimator's geometric policy. The native graph solver still runs.
        verification=dict(ok=True,reason='test',T_target_source=np.eye(4),
                          translation_sigma=.05,rotation_sigma=.05)
        def accept_first(edge):
            if not b.accepted:
                edge.update(active=True,state='accepted')
        with patch('collab_backend.verify_rgbd',return_value=verification), \
             patch.object(b,'_corroborate',side_effect=accept_first), \
             patch.object(b,'_optimize',wraps=b._optimize) as solve:
            result=b.run(frames)
        self.assertEqual(result['received'],6)
        self.assertEqual(solve.call_count,6)
        self.assertEqual(result['active'],1)
        self.assertEqual(len(result['activation_changes']),1)
        self.assertEqual(result['activation_changes'][0]['receipt_index'],2)
        self.assertTrue(all(submap['aligned'] for submap in b.submaps.values()))

    def test_withdrawn_wrong_alignment_is_not_erased_from_the_score(self):
        I=np.eye(4)
        wrong=I.copy();wrong[0,3]=2.
        def edge(k,T,on):
            return dict(id=k,source='A',target='B',active=on,measurement=T.tolist())
        result=dict(activation_changes=[dict(added=['bad']),dict(added=['right'])],
                    verified=[edge('bad',wrong,False),edge('right',I,True)])
        with tempfile.TemporaryDirectory() as folder:
            truth=Path(folder)/'truth.json'
            truth.write_text(json.dumps(dict(run_id='trial',frames={r:dict(T_world_camera=I.tolist()) for r in ('A','B')})))
            grade(result,truth,'trial')
        self.assertEqual(result['grading']['ever_active'],dict(correct=1,wrong=1,unscored=0))
        self.assertEqual(result['grading']['terminal_active'],dict(correct=1,wrong=0,unscored=0))

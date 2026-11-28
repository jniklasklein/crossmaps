import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from verify_meetings import plan, sweep


class MeetingProbeTests(unittest.TestCase):
    def setUp(self):
        self.windows=[dict(kind='rendezvous',id='meeting',status='closed',start_ns=20_000_000_000,end_ns=40_000_000_000)]

    def test_padding_terminal_cutoff_and_capacity(self):
        frames={str(i):dict(robot_id=robot,stamp_ns=t*1_000_000_000,feature_space_id=space)
                for i,(robot,t,space) in enumerate([('rover_a',12,'s'),('rover_a',11,'s'),
                    ('rover_b',40,'s'),('rover_b',41,'s'),('rover_b',23,'other')])}
        self.assertEqual(plan(self.windows,frames,8.,1)[0][1],[('0','2')])
        frames['extra']=dict(frames['0'])
        with self.assertRaisesRegex(ValueError,'total pairs'):
            plan(self.windows,frames,8.,1)

    def test_replay_is_readonly_and_always_reports_a_to_b(self):
        ids=['a'*20,'b'*20]
        with tempfile.TemporaryDirectory() as td:
            folder=Path(td)
            # Reverse session and checked-ID order. The probe must still
            # verify from A towards B and canonicalize the checked pair.
            state=dict(schema='crossmaps_collaborative_store_v1',robots={'rover_b':'b','rover_a':'a'},
                       config=dict(min_visual_inliers=17,min_overlap=.38,max_registration_rmse=.055),
                       verification_schedule=dict(checked=[ids[::-1]]), sessions={})
            for key,sid in zip(ids,('a','b')):
                state['sessions'][sid]={'keyframe_ids':[key]}
                T=np.eye(4);T[0,3]={'a':1,'b':3}[sid]
                np.savez(folder/f'frame-{key}.npz', metadata=json.dumps(dict(id=key,source_id=sid,robot_id='rover_'+sid,
                         stamp_ns=25_000_000_000, feature_space_id='s')), rgb=np.zeros((16,16,3),np.uint8),
                         depth=np.ones((16,16),np.float32),K=np.eye(3),T_local_camera=T)
            (folder/'state.json').write_text(json.dumps(state))
            (folder/'evaluation.json').write_text(json.dumps(dict(run_id='test',terminal_sample=True,
                 benchmark=dict(status='completed',scenario_id='maze',run_id='test',windows=self.windows))))
            def signatures():
                return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in folder.iterdir()}
            prior=signatures()
            with patch('verify_meetings.verify_rgbd',return_value=dict(ok=True,reason='rgbd_verified',
                       inliers=18,rmse=.02,T_target_source=np.eye(4))) as verifier:
                w=sweep(folder)['windows'][0]
            self.assertEqual(verifier.call_args.args[0]['robot_id'],'rover_a')
            self.assertEqual(verifier.call_args.kwargs,dict(min_inliers=17,min_overlap=.38,max_rmse=.055,matcher_mode='auto'))
            self.assertEqual(w['verified'][0]['T_rover_b_local_from_rover_a_local'][0][3],2)
            self.assertEqual(w['in_saved_check_history'],1)
            self.assertEqual(signatures(),prior)

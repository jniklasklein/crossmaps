"""Boundary tests: corrupt envelopes must not reach dataset reference loaders."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from indoor_motion28 import HZ, STRIDE
from indoor_predict28 import stream
import indoor_evaluate28 as judge
from scene_replay27 import digest


class InputIntegrity(unittest.TestCase):
    def setUp(self):
        cache = tempfile.TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.room = Path(cache.name)/'room0'
        (self.room/'captures').mkdir(parents=True)
        (self.room/'features').mkdir()
        agents = []
        K, T = np.eye(3), np.eye(4)
        for r in ('rover_a','rover_b','rover_c'):
            agents.append(dict(robot=r,frames=1,poses=[T.tolist()],resets=[]))
            k = r+'_00000'
            source = self.room/'captures'/(k+'.npz')
            np.savez(source, K=K, T_local_camera=T, robot=r, epoch=0, stamp_ns=10**9,
                     rgb=np.zeros((4,4,3),np.uint8),depth=np.ones((4,4),np.float32))
            meta = dict(id=k, robot_id=r, feature_space_id='test', surfaces=[],
                        input_sha256=digest(source))
            np.savez(self.room/'features'/source.name, metadata=json.dumps(meta),
                     global_descriptor=np.ones(384,np.float32))
        self.info = dict(name='room0',hz=HZ,stride=STRIDE,K=K.tolist(),
                         status='complete',agents=agents)
        self.write()

    def write(self):
        (self.room/'motion.json').write_text(json.dumps(self.info))

    def test_blind_and_judge_receipts_agree(self):
        views,_,receipt = stream(self.room)
        self.assertEqual(len(views),3)
        names,_,sealed = stream(self.room,images=False)
        self.assertEqual(receipt,sealed)
        self.assertNotIn('rgb',names[0])
        self.assertEqual([x['id'] for x in views],[x['id'] for x in names])

    def test_lost_motion_not_joined(self):
        self.info['agents'][0]['resets'] = [[0,'few_tracks']]
        self.write()
        with self.assertRaisesRegex(ValueError, 'split motion'):
            stream(self.room)

    def test_extra_keyframe(self):
        np.savez(self.room/'features'/'extra.npz',rgb=np.ones(4))
        with self.assertRaisesRegex(ValueError,'Incomplete features'):
            stream(self.room)

    def test_camera_pose_mismatch(self):
        self.info['agents'][0]['poses'][0][0][3] = 2.
        self.write()
        with self.assertRaisesRegex(ValueError, 'Unbound view'):
            stream(self.room)

    def test_changed_receipt_stops_before_truth(self):
        with patch.object(judge,'read_predictions',return_value=({'inputs':{}},{})), \
                patch.object(judge,'reference') as ref:
            with self.assertRaisesRegex(ValueError,'Inputs changed'):
                judge.evaluate(self.room.parent)
            ref.assert_not_called()

    def test_all_scenes_must_be_sealed_first(self):
        pred = self.room/'predictions'
        pred.mkdir()
        (pred/'seal.json').write_text('{}')
        receipt = stream(self.room)[2]
        with patch.object(judge,'read_predictions',return_value=({'inputs':receipt},{})), \
                patch.object(judge,'reference') as ref:
            with self.assertRaises(FileNotFoundError):
                judge.evaluate(self.room.parent)
            ref.assert_not_called()

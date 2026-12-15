import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import transfer_history as history
import transfer_score as e10
from test_s3e_replay import view


class TestTransfer(unittest.TestCase):
    def test_trace_distinguishes_direct_and_majority_conflicts(self):
        x,y = view(0,'rover_a',0),view(1,'rover_b',0)
        with patch.object(history, 'pair_check', return_value=dict(veto=True,conflicts=3,tested=6)):
            self.assertTrue(history.conflict(x,y,np.eye(4),False)['veto'])
            self.assertFalse(history.conflict(x,y,np.eye(4),True)['veto'])
        self.assertIsNone(history.relative({'a':None,'b':np.eye(4)},'a','b'))
        trace = history.Trace([x,y])
        with self.assertRaisesRegex(ValueError,'not reproduced'):
            trace.trace('1','0',np.eye(4),dict(pair=True,extra=0))

    def test_hash_check_both_reference_origins(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/'reference.json'
            path.write_text('{"a": null}')
            manifest = dict(reference_sha256=e10.ev.sha(path))
            self.assertEqual(list(e10.references(root,manifest)),[('reference',dict(a=None))])
            (root/'reference_lidar.json').write_text('{}')
            manifest['reference_lidar_sha256'] = manifest['reference_sha256']
            with self.assertRaisesRegex(ValueError,'changed'):
                list(e10.references(root,manifest))

    def test_local_error_does_not_count_anchors_or_bridge_resets(self):
        frames = [view(i,'rover_a',0,epoch) for i,epoch in enumerate([0,0,1])]
        poses = {f['id']:np.eye(4) for f in frames}
        poses['1'][0,3] = 0.2
        poses['2'][0,3] = 30.
        local = e10.local_control(frames,poses)['rover_a']
        self.assertEqual(local,dict(anchors=2,evaluated=1,rmse_m=.2,rmse_deg=0.))

    def test_grade_requires_both_and_rigid(self):
        fit = dict(ok=True, T_target_source=np.eye(4))
        self.assertEqual(e10.label(fit,None)['outcome'],'unscored')
        truth = np.eye(4)
        truth[1,3] = 0.1
        self.assertEqual(e10.label(fit,truth)['outcome'],'correct')
        truth[1,3] += 1e-5
        self.assertEqual(e10.label(fit,truth)['outcome'],'wrong')
        self.assertEqual(e10.label(fit,np.diag([-1,-1,1,1]))['outcome'],'wrong')
        with self.assertRaises(ValueError):
            e10.label(dict(ok=True,T_target_source=2*np.eye(4)), None)

    def test_one_bad_fit_falsifies_certificate(self):
        fits = {(2,0):dict(outcome='correct'), (3,1):dict(outcome='wrong')}
        self.assertEqual(e10.assess_links([[2,0,3,1]],fits)['wrong'],1)
        fits[3,1]['outcome']='unscored'
        self.assertEqual(e10.assess_links([[2,0,3,1]],fits)['unscored'],1)
        with self.assertRaises(ValueError):
            e10.assess_links([[2,0,2,0]],fits)

    def test_real_gate_reference_direction_missing_label_and_schedule_isolation(self):
        frames = [view(0,'rover_a',0),view(1,'rover_a',.2),
                  view(2,'rover_b',0),view(3,'rover_b',.2)]
        packet = e10.e9.replay(frames,workers=1)
        original = json.dumps(packet)
        ref = {f['id']:f['T_local_camera'] for f in frames}
        grid = e10.exhaustive(frames,2)
        r = e10.evaluate(frames,packet,ref,grid)
        json.dumps(r,allow_nan=False)
        self.assertEqual(r['exhaustive']['correct'],4)
        self.assertEqual(r['exhaustive']['overlap'],dict(queries=2,pairs=4))
        self.assertEqual(r['all_observations']['grid_disagreement'],0)
        self.assertEqual(r['results']['full']['picks']['direct']['correct'],1)
        self.assertEqual(r['results']['cold']['verified'],2)
        ref['3'] = None
        r = e10.evaluate(frames,packet,ref,grid)
        self.assertEqual(r['results']['full']['picks']['direct']['unscored'],1)
        self.assertEqual(r['exhaustive']['with_reference'],2)
        self.assertEqual(json.dumps(packet),original)
        del ref['3']
        with self.assertRaisesRegex(ValueError,'inventory mismatch'):
            e10.evaluate(frames,packet,ref,grid)

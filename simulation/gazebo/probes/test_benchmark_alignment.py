import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from benchmark_alignment import Trial, grade, hits, load_grid, score, sha
from benchmark_alignment_offsets import shifted
from benchmark_alignment_peer import first_promotions


class AlignmentJudgeTests(unittest.TestCase):
    def test_strict_grid_binding_order_and_coverage(self):
        frames = [dict(id='a',robot_id='a'),dict(id='b',robot_id='b')]
        identity = dict(run='demo')
        header = dict(identity=identity,generator=sha(Path(__file__).with_name('alignment_pairs.py')))
        pair = dict(source='b',target='a',verification=dict(ok=False))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'demo.jsonl'
            def grid(rows):
                path.write_text(''.join(json.dumps(r)+'\n' for r in rows))
                return load_grid(path,identity,frames)
            self.assertEqual(list(grid([header,pair])),[('b','a')])
            for bad in ([header],[header,pair,pair],[dict(identity={}),pair],
                        [header,dict(pair,source='a')],[header,dict(pair,verification=dict(ok=True))]):
                with self.assertRaises(ValueError):
                    grid(bad)

    def test_thresholds_and_misses(self):
        self.assertTrue(grade((.10,5.)))
        self.assertFalse(grade((.1001,4.)))
        self.assertFalse(grade((.03,5.01)))
        self.assertEqual(hits({'a':['x','y']},{'a':{'y'},'b':{'z'}}),{'1':0,'2':1,'5':1})
        self.assertRaises(ValueError,Trial,{},'graph',{},oracle={})
        self.assertRaises(ValueError,Trial,{},'oracle',{})

    def test_reversed_measurement(self):
        pose = np.eye(4)
        pose[0,3] = 4.
        trial = Trial({},'global',{('a','b'):dict(T_target_source=pose)})
        v = trial._verify_pair(dict(id='b'),dict(id='a'),'auto')
        self.assertEqual(v['T_target_source'][0,3],-4.)
        self.assertEqual(pose[0,3],4.)
        self.assertEqual(trial.checks,[('a','b')])

    def test_rollbacks_not_erased_and_checks_not_confirmations(self):
        good,bad = ('q','a'),('q','b')
        def row(q,s,checks=(),active=(),poses=None):
            return dict(q=q,s=s,checks=checks,active=active,poses=poses or {})
        poses = dict(q=np.eye(4),a=np.eye(4))
        steps = [row('q',2,[bad],[bad]),row('r',5,[good]),row('s',8,[],[good],poses)]
        report = score(steps,{},[],{'q':{'a'}},{p:dict(ok=True) for p in (bad,good)},poses)
        self.assertEqual(report['immediate_hits'],0)
        self.assertEqual(report['scheduled_hits_by_end'],1)
        self.assertEqual(report['ever_active'],dict(total=2,correct=1))
        self.assertEqual(report['final_active'],dict(total=1,correct=1))
        self.assertEqual(report['first_correct_check_s'],3)
        self.assertEqual(report['first_correct_constraint_s'],6)
        self.assertEqual(report['first_in_tolerance_latest_pair_s'],6)

    def test_offset_preserves_internal_order_and_inputs(self):
        rows = [dict(robot_id=k,id=i,arrival_s=i) for i,k in enumerate('abab')]
        self.assertEqual([x['id'] for x in shifted(rows,'a',5)],[1,3,0,2])
        self.assertEqual([x['arrival_s'] for x in rows],[0,1,2,3])

    def test_confirmations_cannot_pool_different_requesters(self):
        rng = np.random.default_rng(42)
        frames = []
        for i,k in enumerate(('a','b','c','d')):
            robot = 'A' if i%2==0 else 'B'
            pose = np.eye(4)
            pose[0,3] = i*.2
            frames.append(dict(id=k,robot_id=robot,source_id=robot,session_id='one',stamp_ns=i,
                rgb=rng.integers(0,255,(48,64,3),dtype=np.uint8),depth=np.ones((48,64)),K=np.eye(3),
                T_local_camera=pose))
        def verify(x):
            pose = np.eye(4)
            pose[0,3] = x
            return dict(T_target_source=pose,ok=True,reason='test',translation_sigma=.1,rotation_sigma=.1)
        grid = {('b','a'):verify(.2),('c','b'):verify(.2),('d','a'):verify(.6)}
        checks = [dict(source=q,target=t,time_s=i) for i,(q,t) in enumerate(grid)]
        cfg = dict(shadow_mode=False)
        self.assertEqual(first_promotions(dict(checks=checks[:2]),frames,cfg,grid),{})
        first = first_promotions(dict(checks=checks),frames,cfg,grid)
        self.assertEqual(set(first),{'B'})
        self.assertEqual(first['B'][0],2)

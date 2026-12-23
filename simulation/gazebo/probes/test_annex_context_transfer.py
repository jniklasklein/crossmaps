"""Transfer protocol: split integrity, independent grading, fixed schedules and cache."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from annex_context_transfer import CACHE, grade_grid, run, schedules
from annex_score import MODES, rank, sha


def fixture():
    queries,peers,labels = [],[],{}
    for i in range(38):
        robot = 'rover_a' if i<8 else 'rover_b'
        block = 0 if i<14 else (i-14)//4+1
        kind = 'reference' if not block else 'similar' if block<=4 else 'varied'
        key = str(i)
        frame = dict(id=key,robot_id=robot,source_id=robot+':annex',block=block,
                     feature_space_id='native',global_descriptor=np.ones(384),surfaces=[])
        (queries if i<8 else peers).append(frame)
        labels[key] = dict(room=block,kind=kind,T_world_camera=np.eye(4))
    return queries,peers,labels


class TransferTests(unittest.TestCase):
    def test_blind_splits_and_block_validation(self):
        q,p,labels = fixture()
        with patch('annex_context_transfer.rank',wraps=rank) as spy:
            reports = schedules(q,p,labels)
        self.assertEqual(len(spy.call_args_list),7)
        for call in spy.call_args_list:
            for frames in call.args:
                for f in frames:
                    self.assertFalse({'block','room','kind','T_local_camera','index'} & f.keys())
        self.assertEqual([x['peer_views'] for x in reports['positive']['results']],[6,22,14,30])
        self.assertEqual([x['peer_views'] for x in reports['negative']['results']],[16,8,24])
        for trial in reports['negative']['results']:
            self.assertEqual(set(trial['arms']),set(MODES))
            for arm in trial['arms'].values():
                for ids in arm['ranks'].values():
                    self.assertTrue(all(labels[t]['kind']!='reference' for t in ids))
        p[7]['block'] = 0
        with self.assertRaisesRegex(ValueError,'Mixed'):
            schedules(q,p,labels)
        with self.assertRaisesRegex(ValueError,'Expected'):
            schedules(q,p[:-1],labels)

    def test_direction_tolerance_and_disjoint_labels(self):
        _,_,labels = fixture()
        labels['0']['T_world_camera'][0,3] = 1.
        pose = np.eye(4)
        pose[0,3] = 1.
        raw = {('0',key):dict(ok=True,T_target_source=pose) for key in ('8','9','14')}
        raw['0','9']['T_target_source'] = np.linalg.inv(pose)
        checks,correct = grade_grid(raw,labels)
        self.assertEqual(correct,{('0','8')})
        self.assertEqual(checks['0']['14']['error_m_deg'],[0.,0.])
        self.assertTrue(checks['0']['14']['wrong_room'])

    @patch('annex_context_transfer.assess',return_value=dict(veto=False,node_veto=True))
    @patch('annex_context_transfer.geometry.verify_rgbd')
    def test_exhaustive_blind_grid_and_paired_replay(self,verify,guard):
        q,p,labels = fixture()
        def fake_fit(a,b,**options):
            self.assertTrue({'block','T_local_camera','surfaces','room'}.isdisjoint(a.keys()|b.keys()))
            pose = np.eye(4)
            pose[0,3] = (a['stamp_ns']//10**9-1)*.2
            return dict(ok=True,reason='test_fit',translation_sigma=.1,rotation_sigma=.1,
                        T_target_source=pose)
        verify.side_effect = fake_fit
        with tempfile.TemporaryDirectory() as work:
            survey = Path(work)
            captures,features = survey/'captures',survey/'features'
            captures.mkdir()
            features.mkdir()
            for i,f in enumerate(q+p):
                pose = np.eye(4)
                pose[0,3] = i*.2 if i<8 else 0
                labels[f['id']]['T_world_camera'] = pose.tolist()
                path = captures/(f['id']+'.npz')
                rgb = np.random.default_rng(i).integers(256,size=(48,64,3),dtype=np.uint8)
                np.savez(path,index=i,robot=f['robot_id'],block=f['block'],K=np.eye(3),
                         T_local_camera=pose,rgb=rgb,depth=np.ones((48,64),np.float32))
                meta = dict(id=f['id'],robot_id=f['robot_id'],feature_space_id='native',
                            input_sha256=sha(path),surfaces=[])
                np.savez(features/path.name,metadata=json.dumps(meta),global_descriptor=np.ones(384))
            (survey/'truth.json').write_text(json.dumps(labels))
            run(survey,survey/'one.json',1)
            self.assertEqual(verify.call_count,240)
            self.assertEqual(guard.call_count,240)
            report = json.loads((survey/'one.json').read_text())
            arms = report['treatments']
            self.assertEqual(arms['graph']['unique_totals']['all']['true_fits'],48)
            self.assertEqual(arms['nodes']['unique_totals']['all']['vetoed_false'],192)
            reference = arms['nodes']['positive']['reference']['global']
            self.assertEqual(len(reference['lost_true_queries']),8)
            self.assertIsNotNone(reference['first_true_before'])
            self.assertIsNone(reference['first_true_after'])
            for arm in arms['graph']['negative']['combined'].values():
                self.assertEqual(arm['raw'],arm['filtered'])
            run(survey,survey/'two.json',1)
            self.assertEqual(verify.call_count,240)
            self.assertEqual(json.loads((survey/'two.json').read_text())['treatments'],arms)
            self.assertEqual(sha(survey/CACHE),report['cache_sha256'])

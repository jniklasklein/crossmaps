"""Protocol tests for the Annex prior-library experiment."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from annex_score import MODES, cohorts, load, measure, rank, score, sha, surfaces


def frame(key, robot='rover_b', axis=0):
    return dict(id=key, source_id=robot+':annex', robot_id=robot, feature_space_id='native',
                global_descriptor=np.arange(384)==axis,
                surfaces=[dict(quality=1., entity_id='object', local_id='part',
                               points_camera=np.ones((32,3)), dino=(np.arange(384)==axis))])


def label(room, kind):
    pose = np.eye(4)
    pose[0,3] = 10*room
    return dict(room=room,kind=kind,T_world_camera=pose)


class AnnexTests(unittest.TestCase):
    def test_feature_input_and_truth_binding_and_rgb_order(self):
        with tempfile.TemporaryDirectory() as work:
            inputs = Path(work)/'captures'
            features = Path(work)/'features'
            labels = Path(work)/'poses.json'
            inputs.mkdir()
            features.mkdir()
            truth = {}
            for idx, robot in enumerate(('rover_a','rover_b')):
                stem = 'room-label-'+robot
                rgb = np.full((2,2,3),[12,17,255-idx],dtype=np.uint8)
                depth = np.ones((2,2),np.float32)
                path = inputs/(stem+'.npz')
                np.savez(path,index=idx,robot=robot,block=0,K=np.eye(3),
                         T_local_camera=np.eye(4),rgb=rgb,depth=depth)
                meta = dict(id=stem,robot_id=robot,feature_space_id='native',
                            input_sha256=sha(path),surfaces=[])
                np.savez(features/path.name,metadata=json.dumps(meta),global_descriptor=np.ones(384))
                truth[stem] = dict(room=1,kind='reference',T_world_camera=np.eye(4).tolist(),
                                   pixels=hashlib.sha256(rgb.tobytes()+depth.tobytes()).hexdigest())
            labels.write_text(json.dumps(truth))
            queries, peers, _ = load(inputs,features,labels)
            self.assertEqual(len(peers),1)
            self.assertNotIn('room-label',queries[0]['id'])
            self.assertEqual(queries[0]['rgb'][0,0].tolist(),[255,17,12])
            truth[stem]['pixels'] = 'mismatched'
            labels.write_text(json.dumps(truth))
            with self.assertRaisesRegex(ValueError,'different camera'):
                load(inputs,features,labels)
            meta['input_sha256'] = 'wrong'
            np.savez(features/path.name,metadata=json.dumps(meta),global_descriptor=np.ones(384))
            with self.assertRaisesRegex(ValueError,'identity'):
                load(inputs,features,labels)

    def test_isolation_and_structural_filter_before_obfuscation(self):
        obj = dict(local_id='foo',entity_id='one',quality=.8)
        row = dict(surfaces=[dict(obj,entity_id='wall:1'), obj])
        data = dict(s1_dino=np.ones(384),s1_clip=np.ones(512),s1_points_camera=np.ones((6,3)))
        old, = surfaces(row,data,'A',1)
        self.assertNotEqual(old['entity_id'], 'one')
        self.assertEqual(old['entity_id'],surfaces(row,data,'A',1)[0]['entity_id'])
        self.assertNotEqual(old['entity_id'],surfaces(row,data,'A',2)[0]['entity_id'])
        self.assertNotEqual(old['entity_id'],surfaces(row,data,'B',1)[0]['entity_id'])
        with self.assertRaises(ValueError):
            surfaces(row,dict(data,s1_dino=np.ones(512)),'A',1)

    def test_nested_libraries_same_positives_and_fixed_limits(self):
        peers = [frame(str(i),axis=i%4) for i in range(17)]
        labels = {p['id']:label(i,'reference' if not i else 'similar' if i%2 else 'varied')
                  for i,p in enumerate(peers)}
        banks = dict(cohorts(peers,labels))
        self.assertEqual(len(banks),8)
        for k in ('similar','varied'):
            previous = {'0'}
            for n in (2,4,8):
                ids = {f['id'] for f in banks[f'{k}_{n}']}
                self.assertLess(previous,ids)
                self.assertEqual(len(ids),n+1)
                previous = ids
        for n in (1,17):
            arms = rank([frame('q','rover_a')],peers[:n])
            self.assertEqual(set(arms),set(MODES))
            for m in ('cascade','dual'):
                self.assertEqual(len(arms[m]['ranks']['q']),min(16,n))
                self.assertEqual(arms[m]['summary_bytes'],
                                 arms['global']['summary_bytes']+arms['graph']['summary_bytes'])
        with self.assertRaises(ValueError):
            list(cohorts(peers,dict(labels,**{'1':label(2,'similar')})))

    @patch('annex_score.geometry.verify_rgbd')
    def test_all_reference_pairs_and_only_nominated_negatives_checked(self, verify):
        queries = [frame('q','rover_a'),frame('u','rover_a')]
        peers = [frame(t) for t in ('a','b','c','d')]
        labels = {t:label(0,'reference') for t in 'quab'}
        labels.update(c=label(1,'similar'),d=label(2,'varied'))
        def mock_fit(q,t,**kwargs):
            if q['id']=='u':
                return dict(ok=False)
            pose = np.eye(4)
            pose[0,3] = .11 if t['id']=='b' else 0.
            return dict(ok=True,T_target_source=pose)
        verify.side_effect = mock_fit
        arm = dict(ranks={'q':['c','a','d','b'],'u':['a','c','d','b']})
        checks = measure(queries,peers,labels,[dict(arms={'test':arm})],1)
        self.assertEqual(verify.call_count,6)
        self.assertTrue(checks['q']['a']['correct'])
        self.assertFalse(checks['q']['b']['correct'])
        self.assertNotIn('d',checks['q'])
        score(arm,{'q':{'a'}},checks,{'a':8,'c':4})
        self.assertEqual(arm['hits'],{'1':0,'2':1,'5':1,'16':1})
        self.assertEqual(arm['wrong_room_top1'],1)
        self.assertEqual(arm['false_wrong_room'],1)
        self.assertEqual(arm['correct_checks'],1)
        self.assertEqual(arm['checks'],4)
        self.assertEqual(arm['top2_evidence_bytes'],12)
        self.assertEqual(arm['uncached_top2_evidence_bytes'],24)

    def test_no_eligible_queries_still_counts_false_verifications(self):
        arm = dict(ranks={'q':['x'],'u':[]})
        checks = {'q':{'x':dict(ok=True,correct=False,wrong_room=True)}}
        score(arm,{},checks,{'x':100})
        self.assertEqual(arm['hits']['2'],0)
        self.assertEqual(arm['false_checks'],1)
        self.assertEqual(arm['top2_evidence_bytes'],100)

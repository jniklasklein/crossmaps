import json
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_preassignment_dense import hooks, load_features, mask_checksum, METHODS, save_features
from score_preassignment_dense import local


class PreassignmentReplayTests(unittest.TestCase):
    def test_lossless_feature_roundtrip_and_state_dependent_pool_recomputed(self):
        z=np.zeros((4,9),bool);z[:,0]=True
        scores=np.array([.56],np.float32)
        seen=dict(zip(METHODS,[([z],scores),dict(features=scores,meta={'test':1}),
                               (scores,scores),scores]))
        shape=z.shape
        with tempfile.TemporaryDirectory() as work:
            p=Path(work); save_features(p,'rover_a',1,seen,shape,[z])
            cached,h=load_features(p/'rover_a/1.npz',1)
            self.assertEqual(h,mask_checksum([z],shape))
            np.testing.assert_array_equal(cached[METHODS[0]][0],[z])
            target=SimpleNamespace(**{key:lambda *_:'fresh pool' for key in METHODS})
            with ExitStack() as stack:
                hooks(stack,target,{},cached=cached)
                np.testing.assert_array_equal(getattr(target,METHODS[2])()[0],scores)
                self.assertEqual(getattr(target,METHODS[2])(),'fresh pool')

    def test_missing_and_joined_neighbors_are_not_stable_separate(self):
        gt=np.array([[1]*12+[2]*12+[0]*12],dtype=np.int16)
        manifest=dict(robots={'rover_a':[dict(stamp_ns=t,path=f'rover_a/{t}.npz') for t in (1,2,3)]},
                      evaluation=dict(instances={'1':'tile_atrium/terracotta_0','2':'tile_atrium/terracotta_1'}))
        with tempfile.TemporaryDirectory() as work:
            p=Path(work); arm=p/'arm'; (p/'evaluation/rover_a').mkdir(parents=True)
            (arm/'rasters/rover_a').mkdir(parents=True)
            (p/'manifest.json').write_text(json.dumps(manifest))
            for t in (1,2,3):
                np.savez(p/f'evaluation/rover_a/{t}.npz',labels=gt)
                if t!=3:np.savez(arm/f'rasters/rover_a/{t}.npz',stamp_ns=t,local_ids=np.array([],str),
                                 owners=gt if t==1 else np.where(gt,1,0))
            score=local(p,arm)
            self.assertEqual(score['neighbor']['clean_distinct_pairs'],1)
            self.assertEqual(score['neighbor']['clean_pair_opportunities'],3)
            self.assertEqual(score['neighbor']['same_dominant_pot_pairs'],1)
            self.assertEqual(score['by_class']['all']['clean_owned'],2)
            self.assertEqual(score['by_class']['all']['same_clean'],0)

    def test_owner_that_migrates_between_objects_is_not_lifetime_pure(self):
        gt=np.array([[1]*12+[2]*12],dtype=np.int16)
        m=dict(robots={},evaluation=dict(instances={'1':'tile_atrium/terracotta_0','2':'tile_atrium/terracotta_1'}))
        with tempfile.TemporaryDirectory() as work:
            p=Path(work); arm=p/'arm'
            for r in ('rover_a','rover_b'):
                (p/'evaluation'/r).mkdir(parents=True)
                (arm/'rasters'/r).mkdir(parents=True)
                m['robots'][r]=[]
                for t in (1,2,3,4):
                    rel=f'{r}/{t}.npz';m['robots'][r].append(dict(stamp_ns=t,path=rel))
                    np.savez(p/'evaluation'/rel,labels=gt)
                    np.savez(arm/'rasters'/rel,stamp_ns=t,local_ids=np.array([],str),
                             owners=np.where(gt==(1 if t<3 else 2),7,0))
            (p/'manifest.json').write_text(json.dumps(m))
            score=local(p,arm)
            self.assertEqual(len(score['repeatable_clean_local_on_both']),2)
            self.assertEqual(score['lifetime_pure_repeatable_on_both'],[])

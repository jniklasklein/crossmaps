import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from preassign_shared import classify_roster, clip_order, compare_outputs, load_capture, save_capture, swap_mask_channel


class SharedPreassignmentTests(unittest.TestCase):
    def test_roundtrip_preserves_negative_and_new_local_decisions_no_pose_oracle(self):
        x=np.ones((5,5),np.float32)
        rgb=np.ones((5,5,3),np.uint8)
        f=dict(robot_id='rover_a',session_id='local',stamp_ns=10,seq=1,K=np.eye(3),
               T_local_camera=np.eye(4),depth=x,rgb=rgb,feature_space_id='native',
               T_world_camera=np.eye(4)*10,owners_from_truth={'illegal':True},
               surfaces=[dict(entity_id=None,local_id=4,quality=.9,points_camera=np.array([[1.,2.,3.]])),
                         dict(entity_id='test',local_id='abc',quality=.8,points_camera=np.ones((2,3)),dino=np.ones(3))])
        sensor=dict(K=np.eye(3),depth=x,bgr=rgb)
        with tempfile.TemporaryDirectory() as d:
            save_capture(d,f)
            a=load_capture(d,'rover_a',10,sensor)
            self.assertEqual([r['entity_id'] for r in a['surfaces']],[None,'test'])
            self.assertNotIn('T_world_camera',a); self.assertNotIn('owners_from_truth',a)
            self.assertTrue(np.array_equal(a['surfaces'][0]['points_camera'],f['surfaces'][0]['points_camera']))
            with self.assertRaises(FileExistsError):save_capture(d,f)
            with self.assertRaisesRegex(ValueError,'not from this'):load_capture(d,'rover_a',10,dict(sensor,depth=x+1))

    def test_ledger_not_numeric_local_ids_or_first_guess(self):
        pots=['tile_atrium/terracotta_0','tile_atrium/terracotta_1']
        ids=['a1','b1','a2','b2']
        robots=dict(zip(ids,['rover_a','rover_b']*2))
        votes={k:{k[0]:pots[k[0]=='b']} for k in ids}
        steps=[(k,[('a','published'),('b','published')] if k==ids[-1] else []) for k in ids]
        result=classify_roster(ids,votes,steps,robots)
        self.assertEqual(result['counts'],{'conflicting':1})
        self.assertTrue(result['groups']['published']['pot_mix'])
        self.assertEqual(classify_roster(ids,votes,[(k,[]) for k in ids],robots)['groups'],{})
        votes['b2']={'b':None}
        self.assertEqual(classify_roster(ids,votes,steps,robots)['counts'],{'insufficient_labels':1})
        votes['b1']={'b':pots[0]}; votes['b2']=votes['b1']
        self.assertEqual(classify_roster(ids,votes,steps,robots)['counts'],{'both_agree':1})

    def test_duplicate_rover_capture_not_second_view(self):
        e=dict(stamp_ns=4,path='ignored')
        with self.assertRaises(ValueError):clip_order(dict(robots=dict(rover_a=[e,e],rover_b=[e])))

    def test_mask_counterfactual_replaces_channel_without_duplicating_primary_or_votes(self):
        base=dict(robot_id='rover_b',session_id='b',seq=8,stamp_ns=900,T_local_camera=np.eye(4))
        primary=dict(local_id='22',entity_id='3'); src_patch=dict(local_id='m',entity_id='mask:1')
        target_patch=dict(local_id='n',entity_id='mask:part:2')
        f=dict(base,surfaces=[primary,src_patch]); g=dict(base,surfaces=[dict(local_id='50',entity_id='9'),target_patch])
        self.assertEqual(swap_mask_channel(f,g)['surfaces'],[primary,target_patch])
        self.assertIs(swap_mask_channel(f,g)['surfaces'][0],primary)
        with self.assertRaises(ValueError):swap_mask_channel(f,dict(g,stamp_ns=901))
        with self.assertRaises(ValueError):swap_mask_channel(dict(f,part_mask_pairs=[dict(local_ids=['22','m'])]),g)

    def test_compare_physical_targets_not_counts_or_arbitrary_canonical_names(self):
        def result(states):
            facts=dict(objects={k:dict(final_state=s) for k,s in states.items()}, states={})
            return dict(captures=2,clip_manifest_sha256='clip',config_sha256='cfg',feature_spaces=['test'],
                        retained_capture_ids=['a','b'],strict_on_retained=facts,strict_on_all_sensor_observations=facts)
        a=result({'pot 1':'shared','pot 2':'one_local'}); b=result({'pot 1':'both_local','pot 2':'shared'})
        delta=compare_outputs(a,b)['grade']['strict_on_retained']
        self.assertEqual(delta['lost'],['pot 1']); self.assertEqual(delta['gained'],['pot 2'])
        with self.assertRaisesRegex(ValueError,'Unpaired'):compare_outputs(a,dict(b,config_sha256='other'))

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'probes'))
sys.path.insert(0,str(HERE.parents[1]/'crossmaps_dino_experimental'))
from collab_structural_surfaces import Patch, agreement, link_patches
from object_truth import instance_key, physical_instance_key
from replay_scene_entities import route_heads,registered_predictions
from score_dense_links import annotate, score_predictions, by_family


def pred(key,frames,obs=0, state='confirmed'):
    return dict(id=key,state=state,score=.9,members=[
        dict(robot_id=r,witnesses=[dict(frame_id=f,obs_id=str(obs)) for f in ff]) for r,ff in zip(('rover_a','rover_b'),frames)])


class SceneIdentityTests(unittest.TestCase):
    def test_distinct_physical_ontology_does_not_change_old_denominator(self):
        f=lambda v:physical_instance_key('maze_architecture',v)
        self.assertNotEqual(f('west'),f('east'))
        self.assertEqual(f('stack_return'),f('stack_return_rail'))
        self.assertNotEqual(f('parquet'),f('south'))
        self.assertEqual(instance_key('maze_architecture','north'),0)
        self.assertEqual(physical_instance_key('reading_nook','binding_0_3'),instance_key('reading_nook','binding_0_3'))

    def test_two_clean_witnesses_do_not_justify_two_ids_for_one_object(self):
        frames=[['a'],['b']]
        ann={(f,'0'):dict(truth='book',robot_id=r,iou=.82,neighbor_spill=False) for r,f in [('rover_a','a'),('rover_b','b')]}
        results=score_predictions([pred('x',frames),pred('y',frames)],ann,{'book','lamp'})
        self.assertEqual(results['outcomes'],{'correct':2,'duplicate_correct':1})
        self.assertEqual(results['strict_unique_precision'],.5)
        self.assertEqual(results['unique_clean_both_mask_iou50'],1)
        self.assertEqual(by_family(results,{'book','lamp'})['furnishing']['recovered'],1)
        ann['b','0']['robot_id']='rover_a'
        with self.assertRaises(ValueError):score_predictions([pred('x',frames)],ann,{'book'})

    def test_void_is_not_agreement_and_touching_objects_report_spill(self):
        labels=np.array([[1]*8+[2]*2,[-1]*10]);sizes=np.array([0,8,2]);mask=np.ones(labels.shape,bool)
        self.assertEqual(annotate(labels,mask,{1:'a',2:'b'},sizes,'r')['iou'],.4)
        labels=np.tile(labels,(4,1))
        a=annotate(labels,np.ones(labels.shape,bool),{1:'a',2:'b'},sizes*4,'r')
        self.assertEqual(a['truth'],'a');self.assertTrue(a['neighbor_spill'])
        self.assertEqual(annotate(labels,labels<0,{1:'a',2:'b'},sizes*4,'r')['kind'],'unknown')

    def test_surface_alias_requires_same_surface_on_both_robots(self):
        frames=[['a'],['b']];dense=pred('object',frames);wall=pred('w',frames)
        om=np.ones((1,3,3),bool);pm=om.copy()
        kept,aliases=route_heads([dense],[wall],lambda f:(om,pm))
        self.assertEqual((kept,aliases),([],{'object':'w'}))
        kept,aliases=route_heads([dense],[wall],lambda f:(om,pm if f=='a' else ~pm))
        self.assertEqual((len(kept),aliases),(1,{}))
        wall['state']='provisional'
        self.assertEqual(route_heads([dense],[wall],lambda f:(om,pm))[1],{})

    def test_parallel_or_disconnected_walls_are_not_matches(self):
        x,z=np.indices((11,11))*.10
        def wall(robot,f,dx=0.,dy=0.):
            p=np.column_stack((x.ravel()+dx,np.zeros(x.size)+dy,z.ravel())).astype('float32')
            return Patch('wall',robot,f,0,np.array([0.,1.,0.]),np.median(p,axis=0),p,1.)
        a,b=wall('a','a1'),wall('b','b1',.1)
        self.assertGreater(agreement(a,b),.22)
        self.assertEqual(agreement(a,wall('b','b2',dy=.20)),0.)
        self.assertEqual(agreement(a,wall('b','b2',dx=3.)),0.)
        self.assertEqual(link_patches([a,b])[0]['state'],'provisional')
        group=link_patches([a,b,wall('a','a2'),wall('b','b2')])
        self.assertEqual(len(group),1)
        self.assertEqual(group[0]['state'],'confirmed')
        self.assertEqual(group[0]['id'],link_patches([a,b])[0]['id'])

    def test_bad_alignment_downgrades_both_roles_but_keeps_observations(self):
        p=pred('object',[['a'],['b']]);w=dict(p,id='wall',kind='wall')
        rows,aliases=registered_predictions([p],[w],{'healthy':False},None)
        self.assertEqual(aliases,{})
        self.assertEqual([r['state'] for r in rows],['provisional','provisional'])
        self.assertEqual(len(rows[0]['members']),2)
        self.assertEqual(p['state'],'confirmed')


if __name__=='__main__': unittest.main()

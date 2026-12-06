from pathlib import Path
import unittest
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_part_groups import Backend, apply_ids, fresh_backend, graph, group_audit, match_step, pending_audit
from score_entities import BACKGROUND, uid


class PartReplayTests(unittest.TestCase):
    def test_overrides_never_mutate_raw_surfaces_or_other_arms(self):
        f=dict(id='a', surfaces=[dict(local_id=1,entity_id=None),dict(local_id='2',entity_id='7')])
        arm=apply_ids([f],{('a','1'):'5',('a','2'):'5'})
        self.assertEqual([s['entity_id'] for s in arm['a']['surfaces']],['5','5'])
        self.assertEqual([s['entity_id'] for s in f['surfaces']],[None,'7'])
        self.assertEqual(apply_ids([f],{})['a']['surfaces'],f['surfaces'])

    def test_each_matcher_starts_without_stale_cross_rover_links(self):
        class Matcher:
            def _update_entities(self):
                # Two frames can produce a new decision, not the saved decision.
                if len(self.keyframes)>1:
                    self.entity_links['new']={'id':'new','members':['real_a','real_b']}
                    self._entity_cache=[{'id':'g','members':[{'id':'real_a'},{'id':'real_b'}]}]
        b=Matcher()
        b.store_dir=Path('/unused')
        b.entity_links={'old':{}}; b.entity_registry={'old':{}}; b.entity_exclusions={'old'}
        b._entity_cache=['old']; b.entity_aliases={'old':'old_group'}
        x,y=fresh_backend(b),fresh_backend(b)
        a=dict(id='one',surfaces=[]); c=dict(id='two',surfaces=[])
        match_step(x,[a,c],{})
        match_step(y,[a],{})
        self.assertEqual(list(x.entity_links),['new'])
        self.assertEqual(graph(y,'r','test')['global_entities'],[])
        self.assertEqual(b._entity_cache,['old']); self.assertEqual(b.entity_links,{'old':{}})
        self.assertIsNone(x.store_dir)

    def test_production_matcher_can_gain_a_corroborated_link_from_part_assignment(self):
        b=Backend({'shadow_mode':False})
        cloud=np.column_stack((np.mgrid[0:.4:.06,0:.4:.06].reshape(2,-1).T,np.ones(49)))
        frames=[]
        for robot in ('A','B'):
            b.submaps[robot]=dict(aligned=True,T_world_submap=np.eye(4),T_local_submap=np.eye(4))
            for n in (0,1):
                pose=np.eye(4);pose[0,3]=.2*n
                entity=(str(n) if robot=='A' else '0')
                frame=dict(id=robot+str(n),robot_id=robot,session_id='s',submap_id=robot,stamp_ns=(n+1)*1_000_000_000,
                           feature_space_id='same',T_local_camera=pose,T_submap_camera=pose,
                           _view_thumbnail=np.array([n],dtype=float),surfaces=[dict(local_id=str(n),
                               entity_id=entity,dino=np.array([1.,0.]),clip=None,quality=1.,
                               points_camera=cloud-pose[:3,3])])
                frames.append(frame)
        base,updated=fresh_backend(b),fresh_backend(b)
        match_step(base,frames,{})
        self.assertEqual([l['state'] for l in base.entity_links.values()],['proposed','proposed'])
        match_step(updated,frames,{('A1','1'):'0'})
        link,=updated.entity_links.values()
        self.assertTrue(link['independently_corroborated'] and link['active'])
        self.assertEqual(len(updated._entity_cache),1)
        self.assertEqual(len(updated._entity_cache[0]['members']),2)

    def test_part_audit_scores_original_endpoint_and_does_not_reward_structure(self):
        def row(frame,sid,eid,label):
            return dict(robot='A',session='s',frame=frame,raw_sid=sid,raw_eid=eid,truth=label)
        rows=[row('f1','1','7','chair'), row('f2','1','7','chair'),
              row('f1','2',None,'chair'), row('f2','2',None,'chair'),
              row('f3','3','8','book'), row('f4','3','8','book'),
              row('f2','4','9',BACKGROUND),row('f1','5',None,BACKGROUND),
              row('f1','6',None,None)]
        h=group_audit(rows,{}, {('f1','2'):'7',('f2','2'):'7',('f3','3'):'7',
                                ('f4','3'):'7',('f1','5'):'9',('f1','6'):'7'})
        self.assertEqual(h['counts'],dict(different=1,same_object=1,structure_only=1,unscored=1))

    def test_pending_comparison_uses_counterfactual_ids_and_excludes_old_and_active_links(self):
        rows=[dict(robot='A',session='s',frame='a',raw_sid='1',raw_eid=None,truth='chair'),
              dict(robot='B',session='s',frame='b',raw_sid='2',raw_eid='7',truth='chair')]
        ids=[uid('entity','A','s','9'),uid('entity','B','s','7')]
        edge=dict(state='proposed',compatible_current=True,alignment_valid=True,members=ids)
        links=[edge,dict(edge,compatible_current=False),dict(edge,state='accepted')]
        self.assertEqual(pending_audit(rows,{},links)['unscored'],1)
        self.assertEqual(pending_audit(rows,{('a','1'):'9'},links),
                         dict(same_object=1,different=0,structure_only=0,unscored=0))


if __name__=='__main__':unittest.main()

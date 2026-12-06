from pathlib import Path
import sys
import unittest
from types import SimpleNamespace
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_patch_edges import patch_edges,certificate_label,error_in_truth_space,compact_patch_reviews


def f(fid,x):
    p=np.eye(4);p[0,3]=x
    return dict(id=fid,T_local_camera=p,_view_thumbnail=np.full((4,4),x),submap_id=fid)


def w(a,b,seg='B22',score=.85):
    return dict(frames=[a,b],local_ids=['A12',seg],score=score,feature_space_id='rgb',
                dino=.86,hits=[15,18],coverage=[.5,.45],residual_m=.035,extent_m=[.16,.08],center_world=[1.,.1,.3])


class PatchEdgeTests(unittest.TestCase):
    def test_keeps_stable_nonbinding_patch_even_if_parents_never_accepted(self):
        fs={x:f(x,i*.2 if x.startswith('a') else 0.) for i,x in enumerate(['a1','a2','b1','b2'])}
        e=dict(active=False,members=['A','B'],witness_parts=[w('a1','b1'),w('a2','b2')])
        r=patch_edges([e],fs);self.assertEqual(len(r),1)
        self.assertEqual(r[0]['state'],'supported');self.assertFalse(e['active'])
        self.assertEqual(len(r[0]['certificate']),2)

    def test_zero_parallax_or_competing_neighbor_are_only_tentative(self):
        fs={x:f(x,0.) for x in ['a1','a2','b1','b2']}
        e=dict(members=['A','B'],witness_parts=[w('a1','b1'),w('a2','b2')])
        self.assertEqual(patch_edges([e],fs)[0]['state'],'tentative')
        fs['a2']=f('a2',.2)
        c=dict(members=['A','C'],witness_parts=[w('a1','b1','C5',.84),w('a2','b2','C5',.84)])
        self.assertTrue(all(r['reason']=='competing_part' for r in patch_edges([e,c],fs)))

    def test_dashboard_rows_are_nonbinding_bounded_and_optional_truth_is_scoped(self):
        fs={x:{**f(x,i*.2 if x[0]=='a' else 0.),'robot_id':x[0],'session_id':x[0]+'session'}
            for i,x in enumerate(['a1','a2','b1','b2'])}
        e=dict(active=False,members=['A','B'],witness_parts=[w('a1','b1'),w('a2','b2')])
        raw=patch_edges([e],fs)
        s=compact_patch_reviews(fs.values(),[e],[])
        self.assertEqual((s['supported_count'],s['displayed_count']),(1,1))
        self.assertEqual(s['items'][0]['members'][0],dict(robot_id='a',session_id='asession',parent_uid='A',local_segment_id='A12'))
        self.assertNotIn('oracle_class',s['items'][0]); self.assertFalse(s['items'][0]['parents_linked'])
        g=[dict(id='linked',members=[dict(id='A'),dict(id='B')])]
        out=compact_patch_reviews(fs.values(),[e],g,scored_edges=[dict(raw[0],contact='same_object')])
        self.assertTrue(out['items'][0]['parents_linked']);self.assertEqual(out['items'][0]['oracle_class'],'same_object')
        stale=dict(raw[0],certificate=[dict(frames=['old','other'])],contact='different')
        self.assertNotIn('oracle_class',compact_patch_reviews(fs.values(),[e],[],scored_edges=[stale])['items'][0])
        self.assertEqual(compact_patch_reviews(fs.values(),[e],[],limit=0),dict(supported_count=1,displayed_count=0,items=[]))
        self.assertFalse(e['active'])

    def test_strict_scoring_never_turns_missing_or_mixed_views_into_correct(self):
        self.assertEqual(certificate_label([['x','x'],['y','y']]),'inconsistent')
        self.assertEqual(certificate_label([['x','x'],[None,'x']]),'unknown')
        self.assertEqual(certificate_label([['x','x'],['x','y']]),'different')

    def test_oracle_checks_estimator_chosen_pairs_without_refitting(self):
        a,b=f('a',0.),f('b',0.)
        n=SimpleNamespace(submaps={k:dict(T_local_submap=np.eye(4),T_world_submap=np.eye(4)) for k in ('a','b')})
        moved=np.eye(4);moved[0,3]=.5; truth={'a':dict(T_world_camera=np.eye(4)),'b':dict(T_world_camera=moved)}
        p=np.array([[0.,0.,1.],[.5,0.,1.]])
        np.testing.assert_allclose(error_in_truth_space([(a,p),(b,p)],n,truth),.5)

import unittest

import numpy as np

from collab_identity36 import IdentityMemory


def capture(robot, index, motion=.20, other=False):
    key = robot+str(index)
    pose = np.eye(4)
    pose[0,3] = index*motion
    pts = np.array([[x,y,1.] for x in (0.,.02,.04) for y in (0.,.02,.04)])-pose[:3,3]
    p = dict(points=pts,owner='main',quality=.9,aux=False,recognition_only=False,
             dino=np.array([1.,0.]),clip=np.array([0.,1.]))
    parts = {'core':p}
    if other:
        parts['second'] = dict(p,points=pts+[.075,0.,0.])
    return dict(id=key,time=index,session='s',feature_space='d',robot=robot,parts=parts,local=pose,
                pose=pose,component=0)


def event(i, j=None, *, ranked=True, state='confirmed', peer='B'):
    return dict(q='A'+str(i),t=peer+str(i if j is None else j),state=state,
                available=i+1,check=i+1,pairs=[dict(a='core',b='core')] if ranked else [])


def memory(**options):
    m = IdentityMemory()
    for i in range(2):
        for robot in ('A','B'):
            m.revise(capture(robot,i,**options))
        m.replace(event(i))
    return m


class TestPersistent(unittest.TestCase):
    def test_promotion_and_revalidation_without_poisoning_source(self):
        m = memory()
        self.assertFalse(m.snapshot(1)['entities'])
        result = m.snapshot()['entities']
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['since'],2)
        m.replace(event(0,state='deferred'))
        self.assertFalse(m.snapshot()['entities'])
        m.replace(event(0))
        b = capture('B',1)
        m.revise(dict(b,pose=np.eye(4) + np.eye(4,k=3)*3))
        self.assertFalse(m.snapshot()['entities'])
        m.revise(b)
        self.assertEqual(result,m.snapshot()['entities'])

    def test_repeated_frame_stationary_or_future_proof_does_not_confirm(self):
        m = memory()
        m.replace(event(1,0))
        self.assertFalse(m.snapshot()['entities'])
        self.assertFalse(memory(motion=0).snapshot()['entities'])
        m.replace(dict(event(1,state='later'),available=5))
        self.assertFalse(m.snapshot(4)['entities'])
        self.assertTrue(m.snapshot(5)['entities'])

    def test_oldest_id_survives_third_agent(self):
        m = memory()
        uid = m.snapshot()['entities'][0]['id']
        for i in range(2):
            m.revise(capture('C',i))
            m.replace(dict(event(i,peer='C'),available=i+3,check=i+3))
        obj, = m.snapshot()['entities']
        self.assertEqual(uid,obj['id'])
        self.assertEqual({p['robot'] for p in obj['members']},{'A','B','C'})
        m.replace(dict(event(0,peer='C',state='rejected'),check=3,available=3))
        obj, = m.snapshot()['entities']
        self.assertEqual(uid,obj['id'])
        self.assertEqual({p['robot'] for p in obj['members']},{'A','B'})

    def test_competing_neighbor_blocks_even_ranked_match_and_aux_cannot_vote(self):
        m = memory()
        f = capture('B',1)
        f['parts']['impostor'] = dict(f['parts']['core'],owner='different')
        m.revise(f)
        self.assertFalse(m.snapshot()['entities'])
        f['parts']['impostor']['aux'] = True
        m.revise(f)
        obj, = m.snapshot()['entities']
        self.assertTrue(all(x['part']=='core' for x in obj['members']))

    def test_alignment_and_appearance_required(self):
        for change in (dict(component=2),dict(feature_space='different'),dict(session='new')):
            m = memory()
            m.revise(dict(capture('B',1),**change))
            self.assertFalse(m.snapshot()['entities'])
        m = memory()
        f = capture('B',1)
        f['parts']['core']['dino'] = np.array([0.,1.])
        m.revise(f)
        self.assertFalse(m.snapshot()['entities'])

    def test_pose_only_recovery_is_a_separate_condition(self):
        m = memory()
        for i in range(2):
            m.replace(event(i,ranked=False))
        r = m.snapshot()
        self.assertTrue(r['entities'])
        self.assertFalse(r['control'])
        self.assertFalse(r['seeded'])

    def test_no_join_when_second_robot_separates_touching_parts(self):
        m = memory(other=True)
        obj, = m.snapshot()['entities']
        self.assertTrue(obj['composition'])
        for i in range(2):
            f = capture('B',i,other=True)
            f['parts']['second']['owner'] = 'another'
            m.revise(f)
        groups = m.snapshot()['entities']
        self.assertEqual(len(groups),2)
        self.assertEqual({tuple(set(x['part'] for x in g['members'])) for g in groups},
                         {('core',),('second',)})

    def test_one_sided_neighbor_is_never_promoted_by_local_owner(self):
        m = memory()
        for i in range(2):
            m.revise(capture('B',i,other=True))
        report = m.snapshot(recall=True)
        def assigned(k):
            return {p['part'] for g in report[k] for p in g['members']}
        self.assertIn('second',assigned('unilateral'))
        for k in ('entities','seeded','memory'):
            self.assertEqual(assigned(k),{'core'})

    def test_memory_requires_older_and_independent_captures_from_both_robots(self):
        m = memory()
        m.replace(event(1,state='alone'))
        self.assertFalse(m.snapshot(recall=True)['memory'])  # No lookahead.
        m.replace(event(0,state='alone'))
        m.replace(event(1))
        r = m.snapshot(recall=True)
        self.assertFalse(r['entities'])
        self.assertEqual(r['memory'][0]['links'][0]['revisits'],[['A0','B0']])
        m.revise(capture('B',1,motion=.01))
        self.assertFalse(m.snapshot(recall=True)['memory'])

    def test_equal_older_neighbor_vetoes_memory_recovery(self):
        m = memory()
        m.replace(event(0,state='alone'))
        f = capture('A',0)
        f['parts']['other'] = dict(f['parts']['core'],owner='other')
        m.revise(f)
        self.assertFalse(m.snapshot(recall=True)['memory'])

    def test_recovery_is_disjoint_and_cannot_rename_a_primary_component(self):
        m = memory()
        for i in range(2):
            m.revise(capture('C',i))
        m.replace(dict(event(1,peer='C'),check=3,available=3))
        r = m.snapshot(recall=True)
        self.assertEqual(len(r['entities']),1)
        self.assertEqual(r['entities'],r['memory'])
        self.assertEqual({x['robot'] for x in r['memory'][0]['members']},{'A','B'})

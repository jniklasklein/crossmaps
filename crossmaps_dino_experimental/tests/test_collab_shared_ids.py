import unittest
from copy import deepcopy

from collab_backend import Backend
from collab_shared_ids import shared_camera_ids
from test_collab_backend import observation, pose


class SharedCameraIDsTests(unittest.TestCase):
    def test_real_backend_accept_revoke_and_session_reuse(self):
        b = Backend(dict(verifications_per_keyframe=0, shadow_mode=True))
        sessions = dict(A='a1', B='b1')
        b.ingest(observation('A', session='a1', entity='12'))
        b.ingest(observation('B', session='b1', entity='37', local_pose=pose(3)))
        b.command(dict(action='anchor', robot_id='B', reference_robot_id='A', T_reference_local=pose(-3)))
        s = b.snapshot()
        edge = s['entity_links'][0]['id']
        self.assertEqual(shared_camera_ids(s, 'A', 'a1', sessions), {})  # aligned; not accepted
        b.command(dict(action='accept_entity_link', id=edge))
        s = b.snapshot()
        canonical = next(g['id'] for g in s['global_entities'] if len(g['members']) == 2)
        self.assertEqual(shared_camera_ids(s, 'A', 'a1', sessions), {'12': canonical})
        self.assertEqual(shared_camera_ids(s, 'B', 'b1', sessions), {'37': canonical})
        # Neither a stale image nor an old graph may label a restarted source.
        current = dict(A='a1', B='b2')
        for robot, session in [('A', 'a1'), ('B', 'b1'), ('B', 'b2')]:
            self.assertEqual(shared_camera_ids(s, robot, session, current), {})
        b.command(dict(action='unlink_entities', id=edge))
        self.assertEqual(shared_camera_ids(b.snapshot(), 'A', 'a1', sessions), {})
        # Reaccepting then losing alignment must remove the label even when
        # operator history and member IDs are still retained.
        b.command(dict(action='accept_entity_link', id=edge))
        b.command(dict(action='clear_anchor', robot_id='B'))
        self.assertEqual(shared_camera_ids(b.snapshot(), 'B', 'b1', sessions), {})

    def sample(self):
        sessions = dict(A='s', B='s')
        members = [dict(id='uid-'+k, robot_id=k, session_id=v, local_id='1') for k,v in sessions.items()]
        group = dict(id='shared-id', aligned=True, confidence='cross_source_linked_hypothesis', members=members)
        link = dict(state='accepted', active=True, alignment_valid=True, compatible_current=True,
                    members=[m['id'] for m in members])
        return sessions, dict(robots=[dict(robot_id=k, session_id=v, aligned=True, alignment_state='confirmed')
                                     for k,v in sessions.items()], global_entities=[group], entity_links=[link])

    def test_state_alias_or_replay_score_alone_never_proves_identity(self):
        for change in ({'active':False}, {'state':'proposed'}, {'state':'corroborated'},
                       {'state':'rejected'}, {'alignment_valid':False}, {'compatible_current':None},
                       {'compatible_current':False}, {'reason':'same_source_identity_conflict'}):
            with self.subTest(change=change):
                sessions,s = self.sample()
                s['entity_links'][0].update(change)
                s.update(entity_aliases={'uid-A':'old-shared-id'}, scene_entity_shadow={'confirmed':True})
                self.assertEqual(shared_camera_ids(s, 'A','s',sessions), {})
        sessions,s=self.sample()
        s['robots'][1]['alignment_state']='provisional'
        self.assertEqual(shared_camera_ids(s,'A','s',sessions), {})
        sessions,s=self.sample()
        s['global_entities'][0]['members'].pop()
        self.assertEqual(shared_camera_ids(s,'A','s',sessions), {})

    def test_duplicate_local_id_or_duplicated_global_never_labels_either_side(self):
        for field in ('local_id','id'):
            with self.subTest(field=field):
                sessions,s=self.sample()
                g=deepcopy(s['global_entities'][0])
                g['id']='shared-id' if field=='id' else 'different'
                for m in g['members']:
                    m['id']+='-new'
                    m['local_id']='1' if m['robot_id']=='A' and field=='local_id' else '2'
                s['global_entities'].append(g)
                s['entity_links'].append(dict(s['entity_links'][0],members=[m['id'] for m in g['members']]))
                for robot in sessions:
                    self.assertEqual(shared_camera_ids(s,robot,'s',sessions),{})

    def test_transitive_groups_need_current_path_inside_group(self):
        sessions,s=self.sample()
        sessions['C']='s'
        s['robots'].append(dict(s['robots'][0],robot_id='C'))
        s['global_entities'][0]['members'].append(dict(id='uid-C',robot_id='C',session_id='s',local_id='24'))
        s['entity_links'].append(dict(s['entity_links'][0],members=['uid-B','uid-C']))
        self.assertEqual(shared_camera_ids(s,'C','s',sessions),{'24':'shared-id'})
        s['entity_links'][1]['members'][0]='another-group'
        self.assertEqual(shared_camera_ids(s,'C','s',sessions),{})


if __name__=='__main__': unittest.main()

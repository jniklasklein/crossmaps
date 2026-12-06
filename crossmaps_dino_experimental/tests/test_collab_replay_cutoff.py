from pathlib import Path
import json
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from collab_backend import Backend
from collab_benchmark import MatchEventLog
from collab_replay_cutoff import NAME,write_cutoff,load_cutoff


class TestEstimatorCutoff(unittest.TestCase):
    def setUp(self):
        d=TemporaryDirectory();self.addCleanup(d.cleanup);self.dir=Path(d.name)
        b=self.b=Backend(config={'shadow_mode':False})
        t=np.eye(4); world=t.copy();world[0,3]=.4
        b.robots={'a':'src'};b.reference_session='src'
        b.sessions={'src':dict(id='src',robot_id='a',session_id='s',keyframe_ids=['f'],submap_ids=['p'])}
        b.submaps={'p':dict(id='p',robot_id='a',source_id='src',session_id='s',keyframe_ids=['f'],
                            aligned=True,T_local_submap=t,T_world_submap=world)}
        b.keyframes={'f':dict(id='f',source_id='src',submap_id='p',stamp_ns=20,
                     T_local_camera=t,T_submap_camera=t,points_camera=np.zeros((2,3)),colors=np.ones((2,3),np.uint8))}
        self.digest=write_cutoff(b,self.dir,'run',{'f'})

    def test_estimates_only_and_no_parking_or_truth_payload(self):
        self.b.submaps['p']['T_world_submap'][:3,3]=5
        self.b.constraints['parked']={'kind':'loop','source_frame':'f','target_frame':'later'}
        b=load_cutoff(self.dir,'run',self.digest,self.b.keyframes)
        self.assertFalse(b.constraints);self.assertIsNone(b.store_dir)
        self.assertAlmostEqual(b.submaps['p']['T_world_submap'][0,3],.4)
        data=(self.dir/NAME).read_text()
        for text in ('points_camera','colors','T_world_camera','entity_links','global_entities'):
            self.assertNotIn(text,data)
        with self.assertRaises(FileExistsError):write_cutoff(self.b,self.dir,'run',{'f'})

    def test_digest_cohort_source_and_run_must_match(self):
        for run,digest,frames in [('other',self.digest,self.b.keyframes),('run','bad',self.b.keyframes),
                                  ('run',self.digest,{}),('run',self.digest,{'f':dict(self.b.keyframes['f'],stamp_ns=21)})]:
            with self.assertRaises(ValueError):load_cutoff(self.dir,run,digest,frames)

    def test_native_owner_history_is_causal_and_records_revocation(self):
        log=MatchEventLog()
        group=dict(id='g',members=[dict(id='a'),dict(id='b')])
        log.mark_capture_owners('1',[dict(id='local_a',members=[dict(id='a')])])
        log.mark_capture_owners('2',[group])
        log.mark_capture_owners('3',[])
        got=log.capture_owner_history({'1','2','3'})
        self.assertEqual(got['steps'],[['1',[]],['2',[['a','g'],['b','g']]],['3',[['a',None],['b',None]]]])
        self.assertIsNone(log.capture_owner_history({'2','3'}))
        log._native_owners.CHANGE_LIMIT=2
        log.mark_capture_owners('4',[group])
        self.assertIsNone(log.capture_owner_history({'1','2','3','4'}))

    def test_optional_scene_ledger_distinguishes_no_shared_owners_from_missing(self):
        fids={'1','2','3'}
        log=MatchEventLog()
        self.assertIsNone(log.capture_scene_owner_history(fids))
        group=dict(id='g',members=[dict(id='a',robot_id='a'),dict(id='b',robot_id='b')])
        repaired=dict(group,members=[*group['members'],dict(id='a2',robot_id='a')])
        local=dict(id='L',members=[dict(id='loc1',robot_id='a'),dict(id='loc2',robot_id='a')])
        for fid, native, scene in [('1',[],[local]),('2',[group],[repaired]),('3',[group],[group])]:
            log.mark_capture_owners(fid,native)
            log.mark_capture_scene_owners(fid,scene)
        self.assertEqual(log.capture_scene_owner_history(fids),dict(kind='post_capture_scene_shared_owners_v1',
            steps=[['1',[]],['2',[['a','g'],['a2','g'],['b','g']]],['3',[['a2',None]]]]))
        self.assertEqual(log.capture_owner_history(fids)['steps'][1:], [['2',[['a','g'],['b','g']]], ['3',[]]])
        for missing in (None, [group, repaired]):
            broken=MatchEventLog()
            broken.mark_capture_scene_owners('x',missing)
            self.assertIsNone(broken.capture_scene_owner_history({'x'}))
        limited=MatchEventLog()
        limited._scene_owners.CHANGE_LIMIT=1
        limited.mark_capture_scene_owners('x',[group])
        limited.mark_capture_owners('x',[])
        self.assertIsNone(limited.capture_scene_owner_history({'x'}))
        self.assertEqual(limited.capture_owner_history({'x'})['steps'],[['x',[]]])

    def test_optional_cutoff_keeps_original_native_ledger_first_under_byte_pressure(self):
        log=self.b.match_events=MatchEventLog()
        group=dict(id='g',members=[dict(id='a'),dict(id='b')])
        log.mark_capture_owners('f',[group])
        with TemporaryDirectory() as tmp:
            write_cutoff(self.b,tmp,'run',{'f'})
            p=Path(tmp)/NAME
            native_size=p.stat().st_size
            self.assertNotIn('scene_owner_history',json.loads(p.read_bytes()))
        log.mark_capture_scene_owners('f',[group])
        for limit, expected_scene in [(2**21,True),(native_size,False)]:
            with TemporaryDirectory() as tmp, patch('collab_replay_cutoff.LIMIT',limit):
                write_cutoff(self.b,tmp,'run',{'f'})
                payload=json.loads((Path(tmp)/NAME).read_bytes())
                self.assertIn('native_owner_history',payload)
                self.assertEqual('scene_owner_history' in payload,expected_scene)

    def test_conflict_log_is_causal_optional_and_never_displaces_either_owner_log(self):
        log=self.b.match_events=MatchEventLog()
        group=dict(id='g',members=[dict(id='a'),dict(id='b')])
        log.mark_capture_owners('f',[group]);log.mark_capture_scene_owners('f',[group])
        with TemporaryDirectory() as tmp:
            write_cutoff(self.b,tmp,'run',{'f'})
            original=(Path(tmp)/NAME).read_bytes()
        links={'winner':dict(retained_over_native_claims=['other'],operator_decision=False),
               'other':dict(competing_link_ids=['winner'])}
        log.mark_capture_contests('f',links)
        with TemporaryDirectory() as tmp,patch('collab_replay_cutoff.LIMIT',len(original)):
            write_cutoff(self.b,tmp,'run',{'f'})
            self.assertEqual((Path(tmp)/NAME).read_bytes(),original)
        log.mark_capture_contests('g',links);log.mark_capture_contests('h',{})
        snapshot=json.loads(json.dumps(log.capture_contests({'f','g','h'})))
        self.assertEqual(snapshot['changes'],[['f',[['other',['occupied',['winner']]],
            ['winner',['retained_rgbd',['other']]]]],['h',[['other',None],['winner',None]]]])
        self.assertIsNone(log.capture_contests({'g','h'}))
        log.mark_capture_contests('i',{'u':dict(competing_link_ids=['1','2','3','4','5'])})
        self.assertIsNone(log.capture_contests({'f','g','h','i'}))

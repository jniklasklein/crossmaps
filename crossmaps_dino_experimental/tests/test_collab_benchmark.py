"""Benchmark clocks, population labeling and cutoff semantics, without Gazebo."""
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import numpy as np

from collab_backend import Backend
from collab_benchmark import BenchmarkReport, MatchEventLog
from collab_evaluation import error
from test_collab_backend import observation, pose


def frame(key, sim_s, receipt_s=100.):
    return dict(id=key, robot_id='rover_a' if key.startswith('a') else 'rover_b',
                stamp_ns=int(sim_s * 10**9), received_monotonic=receipt_s)


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name)/'route.json'
        self.now = 90.
        self.plan = dict(id='twins', appearance='distinct', experiment={'retrieval_mode':'geometry'},
                         phases=[dict(id='office', kind='alias_negative'), dict(id='meeting', kind='rendezvous')])
        self.score = BenchmarkReport(self.plan, self.path, run_id='run')
        self.log = self.score.log = MatchEventLog(clock=lambda: self.now)
        self.route = dict(schema=1, run_id='run', scenario_id='twins', status='driving', windows=[])
        self.alias = self.window('office', 'alias_negative', 10, 20, 99, 109)
        self.meeting = self.window('meeting', 'rendezvous', 30, None, 122., None)
        self.route['windows'] = [self.alias, self.meeting]
        self.write()

    @staticmethod
    def window(id, kind, start, end, wall, stop):
        return dict(id=id,kind=kind,completed=end is not None,start_ns=int(start*1e9),
                    end_ns=None if end is None else int(end*1e9),start_monotonic_s=wall,end_monotonic_s=stop)

    def write(self):
        self.route['updated_unix'] = time.time()
        self.path.write_text(json.dumps(self.route))

    def report(self, gt=None, frames=()):
        return self.score.snapshot(gt or {}, error, 'run', frames)

    def test_wall_detection_latency_and_capture_age_not_conflated(self):
        a,b = frame('a', 31, 123),frame('b', 32, 124.)
        self.now = 127.
        self.log.mark('proposed', a,b)
        self.now = 129.
        self.log.mark('proposed', b,a)  # reverse rediscovery does not replace first or double count
        self.log.mark('checked', a,b)
        self.log.mark('verified', a,b,pose(x=2))
        self.now = 135.
        self.log.mark('auto_accepted', b,a, pose(x=-2))
        stats = self.report({'a':pose(x=5),'b':pose(x=3)}, [a,b])
        self.assertEqual(stats['experiment']['retrieval_mode'], 'geometry')
        r=stats['windows'][1]
        self.assertEqual(r['counts']['proposed'],1)
        self.assertEqual(r['counts']['correct_auto_accepted'],1)
        self.assertEqual(r['retained_captures'],{'rover_a':1,'rover_b':1})
        self.assertEqual(r['first_wall_s']['proposed'],5.)
        self.assertEqual(r['first_wall_s']['verified'],7.)
        self.assertEqual(r['first_wall_s']['correct_verified'],7.)
        self.assertEqual(r['first_capture_sim_s']['verified'],2.)
        self.assertEqual(r['first_wall_s']['correct_auto_accepted'],13.)
        self.assertEqual(stats['overall']['first_wall_s']['correct_auto_accepted'],45.)
        self.assertEqual(r['proposal_receipt_latency_s'],dict(samples=1,p50=3.,p95=3.))

    def test_sync_label_requires_both_views_and_decisions_after_marker(self):
        self.now=125
        for a,b in ((frame('a1', 9),frame('b',11)), (frame('a2',15),frame('b2',32)),
                    (frame('a3',19),frame('b3',35))):
            self.log.mark('proposed',a,b)
        self.now=98.
        self.log.mark('proposed',frame('a4',11),frame('b4',12))
        self.now=126.
        self.log.mark('proposed',frame('a5',12),frame('b5',13))
        result=self.report()
        self.assertEqual(result['overall']['counts']['proposed'],5)
        # Even delayed backfill can be scored for an earlier closed dwell.
        self.assertEqual(result['windows'][0]['counts']['proposed'],1)
        self.assertEqual(result['windows'][0]['first_wall_s']['proposed'],27.)
        self.assertEqual(result['windows'][1]['counts']['proposed'],0)
        self.assertIsNone(result['windows'][1]['first_wall_s']['proposed'])

    def test_false_proposal_not_false_accept_and_missing_truth_unknown(self):
        a,b=frame('a',12),frame('b',13)
        self.now=105.
        self.log.mark('proposed',a,b)
        self.log.mark('verified',a,b)
        counts=self.report()['windows'][0]['counts']
        self.assertEqual(counts['verified'],1)
        self.assertEqual(counts['wrong_auto_accepted'],0)
        self.log.mark('auto_accepted',a,b,pose())
        counts=self.report()['windows'][0]['counts']
        self.assertEqual(counts['unscored_auto_accepted'],1)
        stats=self.report({'a':pose(),'b':pose(7.)})
        self.assertEqual(stats['windows'][0]['counts']['wrong_auto_accepted'],1)
        # Verdict survives the bounded live truth cache.
        self.assertEqual(self.report()['overall']['counts']['wrong_auto_accepted'],1)

    def test_trial_cutoff_and_interrupted_dwell(self):
        self.now=127.
        self.log.mark('proposed',frame('a1',31),frame('b1',32))
        self.now=160.
        self.log.mark('proposed',frame('a2',33),frame('b2',34))
        self.meeting.update(completed=False,end_ns=int(37e9),end_monotonic_s=145.)
        self.route.update(status='cancelled',finished_monotonic_s=145.)
        self.write()
        result=self.report()
        self.assertEqual(result['windows'][1]['status'],'interrupted')
        self.assertEqual(result['overall']['counts']['proposed'],1)
        self.log.mark('proposed',frame('a3',33),frame('b3',34))
        self.assertEqual(len(self.log.pairs),2)
        self.score.interrupt()
        self.assertEqual(self.report()['status'],'invalid')

    def test_rendezvous_revisit_is_separate_from_same_dwell_and_alias_pairs(self):
        # Legacy twin-room manifests have no explicit place identifiers.
        self.plan['id'] = self.route['scenario_id'] = 'twin_rooms_v1'
        self.plan['phases'].append(dict(id='return',kind='rendezvous'))
        self.score = BenchmarkReport(self.plan,self.path,run_id='run')
        self.score.log = self.log
        self.meeting.update(end_ns=int(40e9),end_monotonic_s=154.,completed=True)
        self.route['windows'].append(self.window('return','rendezvous',60,None,184.,None))
        self.write()
        self.now=190.
        self.log.mark('proposed',frame('a1',31),frame('b1',62))
        self.log.mark('proposed',frame('a2',12),frame('b1',62))
        result=self.report()
        row=result['windows'][-1]
        self.assertEqual(row['counts']['proposed'],0)
        self.assertEqual(row['revisit_prior_rendezvous']['counts']['proposed'],1)
        self.assertEqual(row['revisit_prior_rendezvous']['first_wall_s']['proposed'],6.)
        self.assertEqual(result['overall']['counts']['proposed'],2)

    def test_three_maze_landmarks_are_not_revisits(self):
        phases = [dict(id='start',kind='separate_start')] + [dict(id='meet_'+name,kind='rendezvous',place_id=name)
                  for name in ('reading','pump','atrium')]
        self.score = BenchmarkReport(dict(id='rendezvous_maze_v1',phases=phases), self.path,run_id='run')
        self.score.log = self.log
        self.route.update(scenario_id='rendezvous_maze_v1',windows=[self.window(p['id'],p['kind'],t,t+5,t+100,t+105)
                          for p,t in zip(phases,[10,30,50,70])]); self.write()
        self.now = 181.
        self.log.mark('proposed',frame('a1',31),frame('b1',72))  # earlier different place
        self.log.mark('proposed',frame('a2',71),frame('b1',72))  # designated third meeting
        result = self.report()
        self.assertEqual(result['overall']['counts']['proposed'],2)
        self.assertEqual([r['counts']['proposed'] for r in result['windows']], [0,0,0,1])
        self.assertTrue(all(r['revisit_prior_rendezvous'] is None for r in result['windows']))
        self.assertEqual(result['windows'][3]['place_id'],'atrium')

    def test_manifest_or_timing_mismatch_fail_closed(self):
        for field,value in (('scenario_id','not-twins'), ('run_id','old'), ('windows',[self.meeting,self.alias])):
            backup=self.route[field]
            self.route[field]=value
            self.write()
            result=self.report()
            self.assertEqual(result['status'],'invalid')
            self.assertIsNone(result['overall'])
            self.route[field]=backup
        self.path.unlink()
        self.assertEqual(self.report()['status'],'waiting')

    def test_bounded_event_loss_is_explicit_and_original_first_survives(self):
        self.log.capacity=1
        self.now=104.
        self.log.mark('proposed',frame('a1',12),frame('b1',13))
        self.now=107.
        self.log.mark('proposed',frame('a2',14),frame('b2',15))
        summary=self.report()
        self.assertFalse(summary['complete_telemetry'])
        self.assertEqual(summary['dropped_events'],1)
        self.assertEqual(summary['windows'][0]['first_wall_s']['proposed'],5.)

    def test_backend_observer_records_real_retrieval_and_verification_not_manual_accept(self):
        backend=Backend(dict(verifications_per_keyframe=1,shadow_mode=True))
        self.assertIsNone(backend.match_events)
        backend.match_events=self.log
        a,b=observation('rover_a'),observation('rover_b')
        backend.ingest(a); backend.ingest(b)
        row,=self.log.pairs.values()
        self.assertEqual(set(row['events']), {'proposed','checked','verified'})
        loop=next(e for e in backend.constraints.values() if e['kind']=='loop')
        backend.command(dict(action='accept_constraint',id=loop['id']))
        self.assertNotIn('auto_accepted',row['events'])
        self.assertFalse(self.report()['protocol_clean'])

    def test_corroboration_records_new_and_prior_automatic_accepts_including_reverse(self):
        backend=Backend(dict(verifications_per_keyframe=1,shadow_mode=False))
        backend.match_events=self.log
        backend.ingest(observation('rover_a')); backend.ingest(observation('rover_b'))
        # Force the independent-view predicate only; exercise real transitions.
        with patch.object(backend,'_distinct_views',return_value=True):
            backend.ingest(observation('rover_a',seq=2))
        count=sum('auto_accepted' in row['events'] for row in self.log.pairs.values())
        self.assertGreaterEqual(count,2)


if __name__=='__main__':
    unittest.main()

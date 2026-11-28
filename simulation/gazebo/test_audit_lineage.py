import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np
from probes.audit_lineage import audit, identifier


class LineageTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        self.runs=self.root/'recordings'
        self.sim=self.root/'sim'
        self.runs.mkdir(); self.sim.mkdir()

    @staticmethod
    def write(path,obj):
        path.write_text(json.dumps(obj))

    def fixture(self,tag,seed,late=False):
        folder=self.runs/('benchmark-'+tag); ev=folder/'evidence'; diagnostics=self.sim/tag
        ev.mkdir(parents=True); diagnostics.mkdir()
        self.write(folder/'.crossmaps-run.json',dict(run_id=folder.name,created_unix=0))
        self.write(diagnostics/'truth.json',dict(run_id=tag))
        self.write(diagnostics/'experiment.json',dict(run_id=tag))
        self.write(diagnostics/'route.json',dict(run_id=tag,status='completed',windows=[dict(end_ns=10)]))
        self.write(ev/'evaluation.json',dict(run_id=tag,terminal_sample=True,coverage=dict(keyframes=2,associated=2),
              benchmark=dict(run_id=tag,status='completed',scenario_id='twin_rooms_v1')))
        sessions,robots,submaps={}, {}, {}
        for r in ('rover_a','rover_b'):
            sid=seed+r; source=robots[r]=identifier('source',r,sid)
            sub=identifier('submap',r,sid,0)
            frames=[]
            for seq in range(2 if late and r=='rover_b' else 1):
                f=identifier('keyframe',r,sid,seq); frames.append(f)
                meta=dict(id=f,source_id=source,robot_id=r,session_id=sid,submap_id=sub,seq=seq,stamp_ns=1+10*seq)
                np.savez_compressed(ev/('frame-'+f+'.npz'),metadata=np.array(json.dumps(meta)))
            sessions[source]=dict(id=source,robot_id=r,session_id=sid,keyframe_ids=frames,submap_ids=[sub])
            submaps[sub]=dict(id=sub,source_id=source,robot_id=r,session_id=sid,keyframe_ids=frames)
        self.write(ev/'state.json',dict(schema='crossmaps_collaborative_store_v1',sessions=sessions,
               robots=robots,submaps=submaps,reference_session=robots['rover_a'],pending_anchors=[],
               candidates={},constraints={}))
        return folder

    def test_census_is_read_only_and_separates_frozen_report_from_late_frames(self):
        a=self.fixture('20261124-100000-100','a',late=True)
        b=self.fixture('20261124-110000-101','b')
        old=self.fixture('20261123-110000-200','old')
        def stamps():
            return {p:p.stat().st_mtime_ns for p in self.root.rglob('*')}
        before=stamps()
        result=audit([a,b],self.sim,self.runs,old.name)
        self.assertEqual(before,stamps())
        self.assertTrue(result['ok'])
        self.assertEqual(result['references'],[old.name])
        self.assertEqual(result['identity_overlap']['frames'],
               dict(target_unique=5,reference_unique=2,between_trials_pairwise_collisions=0,shared_with_references=0))
        first=result['trials'][0]
        self.assertEqual(first['coverage_check'],'consistent_with_post_route_frames')
        self.assertEqual(first['post_route_frames'],[dict(robot='rover_b',sequence=1,stamp_ns=11)])

    def test_detects_cross_trial_and_older_map_id_reuse(self):
        a=self.fixture('20261124-100000-100','copied')
        b=self.fixture('20261124-110000-101','copied')
        old=self.fixture('20261123-110000-200','copied')
        result=audit([a,b],self.sim,self.runs,old.name)
        self.assertFalse(result['ok'])
        for k in ('sessions','frames','submaps'):
            self.assertEqual(result['identity_overlap'][k]['between_trials_pairwise_collisions'],2)
            self.assertEqual(result['identity_overlap'][k]['shared_with_references'],2)

    def test_rejects_mixed_archive_and_stale_evaluator_even_if_counts_match(self):
        a=self.fixture('20261124-100000-100','a')
        b=self.fixture('20261124-110000-101','b')
        original=next((a/'evidence').glob('frame-*.npz'))
        saved=original.read_bytes()
        shutil.copyfile(next((b/'evidence').glob('frame-*.npz')),original)
        with self.assertRaisesRegex(ValueError,'Frame metadata'):
            audit([a],self.sim,self.runs,b.name)
        original.write_bytes(saved)
        shutil.copyfile(b/'evidence/evaluation.json',a/'evidence/evaluation.json')
        with self.assertRaisesRegex(ValueError,'run ID mismatch'):
            audit([a],self.sim,self.runs,b.name)

    def test_empty_or_unreadable_reference_is_not_a_clean_audit(self):
        a=self.fixture('20261124-100000-100','a')
        self.assertFalse(audit([a],self.sim,self.runs,'nothing')['ok'])
        (self.runs/'damaged'/'evidence').mkdir(parents=True)
        r=audit([a],self.sim,self.runs,'damaged')
        self.assertFalse(r['ok'])
        self.assertEqual(r['reference_issues'][0]['run'],'damaged')

    def test_capture_just_before_cutoff_can_be_persisted_after_final_poll(self):
        a=self.fixture('20261124-100000-100','a',late=True)
        old=self.fixture('20261123-110000-200','old')
        route=self.sim/'20261124-100000-100'/'route.json'
        r=json.loads(route.read_text());r['windows'][0]['end_ns']=12;self.write(route,r)
        evaluation=a/'evidence'/'evaluation.json'
        e=json.loads(evaluation.read_text());e.update(updated_unix=101,local=[
            dict(robot_id='rover_a',samples=1),dict(robot_id='rover_b',samples=1)])
        self.write(evaluation,e)
        for path in (a/'evidence').glob('frame-*.npz'):
            with np.load(path,allow_pickle=False) as z:
                t=102 if json.loads(str(z['metadata'].item()))['seq']==1 else 100
            os.utime(path,(t,t))
        result=audit([a],self.sim,self.runs,old.name)
        first=result['trials'][0]
        self.assertTrue(result['ok'])
        self.assertEqual(first['coverage_check'],'consistent_with_frames_persisted_after_frozen_sample')
        self.assertEqual(first['post_route_frames'],[])
        self.assertEqual(first['post_poll_files'],[dict(robot='rover_b',sequence=1,stamp_ns=11,file_mtime_after_terminal_poll_s=1)])
        # Don't use mtimes as proof if the per-robot sample counts disagree.
        e['local'][1]['samples']=2;self.write(evaluation,e)
        self.assertFalse(audit([a],self.sim,self.runs,old.name)['ok'])

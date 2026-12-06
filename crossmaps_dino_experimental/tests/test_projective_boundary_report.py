from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from collab_entity_report import attach_entity_score, projective_boundary_summary


class BoundaryReportTests(unittest.TestCase):
    run_id='20261129-124043-999'

    def setUp(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        self.root=Path(temp.name); self.folder=self.root/self.run_id; self.folder.mkdir()
        self.score=self.folder/'projective-boundaries.json'
        self.estimator=self.folder/'probe-estimator-cutoff.json'
        self.estimator.write_bytes(b'original estimator')
        self.digest=hashlib.sha256(self.estimator.read_bytes()).hexdigest()
        self.frozen=self.folder/'probe-keyframe-truth.json'
        self.frozen.write_text(json.dumps(dict(estimator_cutoff_sha256=self.digest,
            run_id=self.run_id,associated=4,retained=4,frames={str(i):{} for i in range(4)})))
        row=dict(tp=2,fp=0,fn=2,iou=.5)
        arms=('native','earlier_same','earlier_both','all_both')
        self.payload=dict(schema=1,run=self.run_id,kind='offline_held_out_surface_ownership',
            digest=self.digest,donors=3,held_out_queries=1,eligible_captures=4,
            roles={arm:{role:dict(row) for role in ('furnishing','floor','wall')} for arm in arms},
            by_name={arm:dict(crate=dict(row)) for arm in arms})
        self.payload['by_name']['all_both']['crate']=dict(tp=1,fp=0,fn=3,iou=.25)
        self.write()

    def write(self):
        self.score.write_text(json.dumps(self.payload))

    def summary(self):
        return projective_boundary_summary(self.run_id,4,self.root)

    def test_projection_does_not_copy_object_names_and_cache_is_detached(self):
        s=self.summary()
        self.assertEqual(s['regressed'],1);self.assertEqual(s['scored_furnishings'],1)
        self.assertEqual(s['iou']['native']['furnishing'],.5)
        self.assertNotIn('crate',str(s))
        s['iou'].clear()
        self.assertEqual(self.summary()['iou']['native']['floor'],.5)

    def test_digest_change_mismatch_malformed_path_and_count_skipped(self):
        self.assertIsNotNone(self.summary())
        self.estimator.write_bytes(b'different estimator')
        self.assertIsNone(self.summary())
        self.estimator.write_bytes(b'original estimator')
        good=deepcopy(self.payload)
        for patch_ in [dict(run='other'),dict(eligible_captures=True),dict(digest='wrong'),
                       dict(held_out_queries=3),dict(schema=True)]:
            self.payload=dict(good,**patch_);self.write()
            self.assertIsNone(self.summary())
        self.payload=good
        self.payload['roles']['native']['furnishing']['iou']=.99;self.write()
        self.assertIsNone(self.summary())
        self.assertIsNone(projective_boundary_summary('../somewhere',4,self.root))

    def test_terminal_only_and_missing_optional_score_does_not_invalidate_map(self):
        good=dict(run_id=self.run_id,terminal_sample=True,status='ready',coverage=dict(associated=4),
                  benchmark=dict(run_id=self.run_id,status='completed',scenario_id='rendezvous_maze_v1'))
        with patch('collab_entity_report._SIMULATIONS',self.root):
            for is_terminal,expected in ((True,True),(False,False)):
                report=dict(good,terminal_sample=is_terminal,projective_boundaries={'from':'copied report'})
                attach_entity_score(report,self.folder)
                self.assertEqual('projective_boundaries' in report,expected)
            self.score.unlink()
            report=dict(good)
            attach_entity_score(report,self.folder)
            self.assertNotIn('projective_boundaries',report);self.assertEqual(report['status'],'ready')
            self.score.symlink_to(self.estimator)
            self.assertIsNone(self.summary())

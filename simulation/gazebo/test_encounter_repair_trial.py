import sys
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from encounter_repair_trial import anchor_pose, material_events, metrics, period, relative
from encounter_twin_negative import SOURCE
from compare_encounter_trials import summary


def shift(x):
    p=np.eye(4);p[0,3]=x
    return p


class EncounterTrial(unittest.TestCase):
    def test_graph_correction_moves_with_exact_capture_anchor(self):
        b=SimpleNamespace(keyframes={'k':dict(submap_id='s', T_submap_camera=shift(1))},
                          submaps={'s':dict(aligned=True,T_world_submap=shift(8))})
        a=('k',shift(2))
        estimated=anchor_pose(b,a)
        self.assertEqual(estimated[0,3],11)
        b.keyframes['k']['T_submap_camera']=shift(-1)
        self.assertEqual(anchor_pose(b,a)[0,3],9)
        self.assertEqual(estimated[0,3],11)
        b.submaps['s']['aligned']=False
        self.assertIsNone(relative([estimated,anchor_pose(b,a)]))

    def test_absence_is_not_zero_error(self):
        d=metrics([None,None])
        self.assertEqual((d['pairs'],d['estimated'],d['within_10cm_5deg']), (2,0,0))
        self.assertIsNone(d['translation_rmse_m'])
        d=metrics([None,(.2,12),(.04,4.)])
        self.assertEqual((d['unavailable'],d['within_25cm_10deg']), (1,1))
        np.testing.assert_allclose(relative([shift(10),shift(12)]),shift(2))

    def test_dwell_timestamp_boundaries_and_negative_sensor_whitelist(self):
        w=[dict(id='meeting',start_ns=10,end_ns=20)]
        self.assertEqual([period(t,w) for t in (9,10,20,21)],[
            'drive_to/meeting','dwell/meeting','dwell/meeting','after_route'])
        self.assertTrue({'T_local_camera','rgb','depth','surfaces'}<=set(SOURCE))
        self.assertFalse(set(SOURCE)&{'T_world_base','T_world_camera','T_submap_camera','id','source_id','submap_id','constraints'})

    def test_scored_material_decisions_survive_candidate_eviction_and_do_not_count_repeats(self):
        b=SimpleNamespace(candidates={'k':dict(verification=dict(material_check='contradiction'))})
        ledger={}
        material_events(b,ledger); material_events(b,ledger)
        b.candidates={'m':dict(verification=dict(material_check='no_veto'))}
        material_events(b,ledger)
        self.assertEqual(ledger,{'k':'contradiction','m':'no_veto'})

    def test_pairing_refuses_different_inputs_even_if_accuracies_would_match(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'a';q=Path(d)/'b'
            cfg=dict(enabled=False,flag='rgbd',config_sha256='config',captures=86,retained=86,
                     recording='one',sensor_measurement_digest='a')
            p.write_text(json.dumps(cfg));q.write_text(json.dumps(dict(cfg,enabled=True,sensor_measurement_digest='b')))
            with self.assertRaisesRegex(ValueError,'Unequal exposure sequence'):
                summary(dict(stock=p,candidate=q),'painted_twin')

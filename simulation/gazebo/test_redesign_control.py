import sys
import json
import tempfile
import unittest
import zipfile
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from score_redesign_control import distribution, verify_archive
from score_preassignment_dense import local


class RedesignControlTests(unittest.TestCase):
    def test_mean_and_tail_are_not_reported_as_median(self):
        x=distribution([1.,2.,9.])
        self.assertEqual((x['n'], x['mean'], x['p50']), (3, 4., 2.))
        self.assertGreater(x['p95'],8.)
        for invalid in ([],[-.1],[float('nan')]):
            with self.assertRaises(ValueError): distribution(invalid)

    def test_fixture_archive_must_contain_same_truth_as_scored(self):
        with tempfile.TemporaryDirectory() as work:
            root=Path(work)
            samples={'manifest.json':b'm', 'sample':b'sensor', 'evaluation/sample':b'truth'}
            (root/'evaluation').mkdir()
            z=root/'run.zip'
            with zipfile.ZipFile(z,'w') as archive:
                for name,payload in samples.items():
                    (root/name).write_bytes(payload)
                    archive.writestr(name,payload)
            self.assertEqual(verify_archive(z,root,['sample'])['bytes'],z.stat().st_size)
            (root/'evaluation/sample').write_bytes(b'other ground truth')
            with self.assertRaisesRegex(ValueError,'mismatch'):
                verify_archive(z,root,['sample'])
            with self.assertRaisesRegex(ValueError,'contents'):
                verify_archive(z,root,['missing'])

    def test_pump_witness_pair_uses_vessels_not_atrium_labels(self):
        labels=np.array([[1]*12+[2]*12+[0]*12],dtype=np.int16)
        with tempfile.TemporaryDirectory() as work:
            p=Path(work); arm=p/'arm'; (p/'evaluation/rover_a').mkdir(parents=True)
            (arm/'rasters/rover_a').mkdir(parents=True)
            manifest=dict(robots={'rover_a':[{'stamp_ns':t,'path':f'rover_a/{t}.npz'} for t in (1,2)]},evaluation={
                'instances':{'1':'pump_gallery/reservoir_0','2':'pump_gallery/reservoir_1'}})
            (p/'manifest.json').write_text(json.dumps(manifest))
            for t in (1,2):
                np.savez(p/f'evaluation/rover_a/{t}.npz',labels=labels)
                np.savez(arm/f'rasters/rover_a/{t}.npz',stamp_ns=t,local_ids=np.array([],str),owners=labels)
            self.assertEqual(local(p,arm)['lifetime_pure_pot_pairs'].get('visible_pot_pairs',0),0)
            stats=local(p,arm,neighbor_prefix='pump_gallery/reservoir_')
            self.assertEqual(stats['lifetime_pure_pot_pairs']['distinct_and_lifetime_pure'],2)

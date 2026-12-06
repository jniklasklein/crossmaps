from pathlib import Path
import sys
import unittest
from unittest.mock import patch
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_layered_parts import prepare_appearance,CAPTURE_DINO_VERSION
from replay_part_extensions import tracklet_audit


class LayeredTests(unittest.TestCase):
    def test_native_encoding_version_and_missing_support_cannot_be_faked(self):
        s=dict(dino=np.array([1.,0.]),capture_dino=np.array([0.,2.],dtype=np.float16))
        f=dict(surfaces=[s,dict(s,capture_dino=None)],feature_space_id='v',capture_dino_version=CAPTURE_DINO_VERSION)
        with patch('part_cues.load_dense_dino',side_effect=AssertionError("no second inference")):
            fresh,source=prepare_appearance([f])
            self.assertEqual(source,'native')
            np.testing.assert_allclose(fresh[0]['surfaces'][0]['dino'],[2**-.5,0.,0.,2**-.5],rtol=1e-5)
            self.assertIsNone(fresh[0]['surfaces'][1]['dino'])
            self.assertNotEqual(fresh[0]['feature_space_id'],f['feature_space_id'])
            self.assertEqual(prepare_appearance([f,dict(f,capture_dino_version='unknown')]),(None,'unrecorded'))
        np.testing.assert_array_equal(s['dino'],[1.,0.])

    def test_neighbor_track_mixture_not_hidden_by_one_dominant_label(self):
        labels=['book1']*8+['book2','<structure>']
        rows=[dict(frame=str(i),raw_sid='t',truth=v) for i,v in enumerate(labels)]
        out=tracklet_audit({'rows':rows},{(r['frame'],'t'):'seed' for r in rows})
        self.assertEqual(out,{'multiple_object_labels':1})

from pathlib import Path
from types import SimpleNamespace
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from evaluate_projective_evidence import attribution,split


class BoundaryScoreTests(unittest.TestCase):
    def test_held_out_pair_and_every_third_never_donate(self):
        v=[SimpleNamespace(key=f'{r}{i}',rover=r) for r in 'AB' for i in range(9)]
        ts={x.key:int(x.key[1:]) for x in v}
        train,test=split(v,ts,['A6','B6'])
        self.assertEqual({x.key for x in test},{f'{r}{i}' for r in 'AB' for i in (1,4,6,7)})
        self.assertFalse({x.key for x in test}&{x.key for x in train})

    def test_donor_class_name_requires_both_sources_and_known_pixels(self):
        a,b=[SimpleNamespace(key=r,rover=r,native=np.ones((10,10),np.int16)) for r in 'AB']
        truth={r:np.full((10,10),3,np.int16) for r in 'AB'}
        self.assertEqual(attribution([a,b],truth),{1:3})
        self.assertEqual(attribution([a],truth),{})
        truth['A'][:]=4
        self.assertEqual(attribution([a,b],truth),{})
        truth['A'][:]=3;truth['B'][:6]=-1
        self.assertEqual(attribution([a,b],truth),{}) # just 40% known, all right

import unittest
from unittest.mock import patch
import numpy as np

from collab_backend import Backend
from collab_material_evidence import contradiction, two_materials
from test_collab_backend import observation


class MaterialEvidenceTests(unittest.TestCase):
    def setUp(self):
        self.a=observation()
        self.a['rgb'][:]=[72,94,105]
        self.b={**self.a,'rgb':self.a['rgb'].copy()}

    def test_inconsistent_materials_even_with_camera_gain(self):
        self.b['rgb'][:,:150]=[143,66,100]
        self.b['rgb'][:,:,2]//=2
        self.assertTrue(contradiction(self.a,self.b,np.eye(4)))
        self.assertTrue(contradiction(self.b,self.a,np.eye(4)))

    def test_global_cast_or_nearer_foreground_is_not_a_paint_conflict(self):
        self.b['rgb'][:,:,2]//=2
        self.assertFalse(contradiction(self.a,self.b,np.eye(4)))
        self.b['rgb'][:,:150]=[160,60,55]
        self.b['depth']=self.a['depth'].copy()
        self.b['depth'][:,:150]=.55
        self.assertFalse(contradiction(self.a,self.b,np.eye(4)))
        self.b['depth'][:]=np.nan
        self.assertFalse(contradiction(self.a,self.b,np.eye(4)))
        self.assertFalse(two_materials([(k,[0.,0.]) for k in range(12)]))

    def test_geometry_fit_does_not_create_factor_when_materials_disagree(self):
        b=Backend(config={'material_contradiction_veto':True,'shadow_mode':False})
        with patch('collab_backend.material_contradiction',return_value=True) as veto:
            b.ingest(observation());b.ingest(observation('B'))
        self.assertGreater(veto.call_count,0)
        self.assertFalse(any(e['kind']=='loop' for e in b.constraints.values()))
        checked=[c for c in b.candidates.values() if c.get('verification')]
        self.assertTrue(checked)
        self.assertTrue(all(c['reason']=='cross_view_material_conflict' and not c['verification']['ok'] for c in checked))

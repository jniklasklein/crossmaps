import unittest

import numpy as np

from collab_backend import Backend, entity_frame_window, validate_config


class PairedWitness(unittest.TestCase):
    def setUp(self):
        self.backend=Backend()
        grid=np.mgrid[0:.6:.04,0:.4:.04].reshape(2,-1).T
        self.cloud=np.column_stack([grid,np.ones(len(grid))])
        self.backend.keyframes={name:{'value':i} for i,name in enumerate('1234')}
        self.backend._distinct_views=lambda x,y: x!=y

    @staticmethod
    def entity(frames,appearance=None):
        return dict(witness_points=frames,witness_appearance={
            k:dict(dino=np.array((appearance or {}).get(k,[1.,0.])),clip=None) for k in frames})

    def test_partial_overlapping_parts_from_independent_views(self):
        a=self.entity({'1':self.cloud[:100],'2':self.cloud})
        b=self.entity({'3':self.cloud[40:],'4':self.cloud[60:]})
        pairs,independent=self.backend._paired_witness(a,b)
        self.assertGreaterEqual(len(pairs),2); self.assertTrue(independent)

    def test_nearby_parallel_surfaces_are_not_the_same_instance(self):
        a=self.entity({'1':self.cloud,'2':self.cloud})
        b=self.entity({'3':self.cloud+[0,0,.09],'4':self.cloud+[0,0,.09]})
        self.assertEqual(self.backend._paired_witness(a,b),([],False))

    def test_only_the_actually_matching_views_corroborate(self):
        a=self.entity({'1':self.cloud,'2':self.cloud+4.})
        b=self.entity({'3':self.cloud,'4':self.cloud},appearance={'4':[0.,1.]})
        pairs,independent=self.backend._paired_witness(a,b)
        self.assertEqual([(x,y) for x,y,_ in pairs],[('1','3')]); self.assertFalse(independent)

    def test_stationary_repeats_cannot_crowd_out_independent_views(self):
        captures = dict.fromkeys(['park6','park5','park4','park3','park2','park1','hall','door'])
        def distinct(a,b):
            return a[:4] != b[:4]
        self.assertEqual(entity_frame_window(captures, distinct, False), list(captures)[:5])
        self.assertEqual(entity_frame_window(captures, distinct, True),
                         ['park6','hall','door','park5','park4'])

    def test_all_parked_keeps_the_newest_actual_captures_not_extra_votes(self):
        captures=list('gfedcba')
        self.assertEqual(entity_frame_window(captures, lambda *a:False, True),list('gfedc'))
        self.assertEqual(entity_frame_window([], lambda *a:False, True),[])
        with self.assertRaises(ValueError):
            validate_config({'entity_view_diversity':'true'})


if __name__=='__main__':
    unittest.main()

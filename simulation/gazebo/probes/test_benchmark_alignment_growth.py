import unittest

import numpy as np

from benchmark_alignment_growth import (ARMS, SEEDS, Backend, descriptor, pack,
                                        plans, rank, rebind, score)
from collab_object_retrieval import _decode


def frame(k, robot='A'):
    return dict(id=k, robot_id=robot, source_id=robot+'-one', feature_space_id='native',
                global_descriptor=np.ones(384), geometry_descriptor=np.ones(8),
                rgb=np.ones((32,32,3),np.uint8),depth=np.ones((32,32),np.float32),
                surfaces=[dict(entity_id='e1',local_id='s1',quality=1.,
                               points_camera=np.ones((30,3)),dino=np.ones(384),clip=np.ones(512))])


class GrowthTests(unittest.TestCase):
    def test_selected_membership_nested_unique_and_reproducible(self):
        rows = list(plans(354))
        self.assertEqual(list(plans(354)),rows)
        self.assertEqual(len(rows),11)
        self.assertEqual(rows[0],(0,None,[]))
        self.assertEqual(rows[-1][2],list(range(354)))
        for seed in SEEDS:
            previous = set()
            for n,selected,indices in rows:
                if seed == selected:
                    self.assertLess(previous,set(indices))
                    self.assertEqual(n,len(set(indices)))
                    self.assertEqual(indices,sorted(indices))
                    previous = set(indices)

    def test_namespace_rebinding_does_not_pollute_track_or_reinclude_structures(self):
        f = frame('x','archive')
        f['surfaces'].append(dict(f['surfaces'][0],entity_id='floor:3'))
        x = pack(Backend(),f,'older')
        for mode in ('graph','compact'):
            source,k,_,rows = _decode(rebind(x[mode],dict(robot='A',source='A-one')))
            self.assertEqual(source,('A','A-one'))
            self.assertEqual(k,'x')
            self.assertEqual([r.track for r in rows],['e:older:e1'])
            self.assertEqual(_decode(x[mode])[0],('archive','archive-one'))

    def test_reject_incompatible_embeddings(self):
        self.assertRaises(ValueError,descriptor,frame('x'),'other')
        f = frame('x')
        f['surfaces'][0]['clip'] = np.ones(384)
        self.assertRaises(ValueError,descriptor,f,'native')

    def test_no_future_views_and_same_prefix(self):
        backend = Backend()
        packets = [pack(backend,frame(a+b,a)) for a,b in (('A','1'),('B','2'),('A','3'))]
        baseline = rank(backend,packets,[])
        x = pack(backend,frame('x','archive'),'older')
        treatment = rank(backend,packets,[x])
        for mode in ARMS:
            self.assertEqual(baseline['ranks'][mode]['A1'],[])
            self.assertEqual(baseline['ranks'][mode]['B2'],['A1'])
            self.assertEqual(treatment['ranks'][mode]['A1'],['x'])
            self.assertEqual(set(treatment['ranks'][mode]['B2']),{'A1','x'})
            self.assertEqual(set(treatment['ranks'][mode]['A3']),{'B2','x'})
        report = score([(0,None,baseline),(1,None,treatment)],{'B2':{'A1'}},{'x'})
        self.assertEqual(report[-1]['arms']['compact']['hits']['2'],1)
        self.assertRaises(ValueError,rank,backend,packets,[x,x])

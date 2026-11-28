from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from coarse_query_rank import rank


def f(key,robot,stamp,hold):
    return dict(id=key,robot_id=robot,stamp_ns=stamp,hold=hold,feature_space_id='one')


class CoarseQueryRankTests(unittest.TestCase):
    def test_strict_other_rover_prefix_common_bank_and_hit_at_k(self):
        rows=[f('n','B',1,'twin_rooms'), f('p','B',5,'gallery_encounter'),
              f('same_stamp','B',10,'gallery_return'), f('future','B',11,'gallery_return'),
              f('q','A',10,'gallery_encounter')]
        seen=[]
        def score(a,b):
            if a['id']=='q': seen.append(b['id'])
            positive=b['id']=='p'
            return dict(dino=float(positive),clip=float(positive),geometry=float(not positive))
        result=rank(rows,score)['gallery_encounter']
        self.assertEqual(seen,['n','p'])
        self.assertEqual(result['eligible_queries'],1)
        self.assertEqual(result['omitted']['queries_without_positive'],1)
        self.assertEqual(result['hits']['geometry'],dict(top1=0,top3=1))
        self.assertEqual(result['hits']['semantic_dino_clip'],dict(top1=1,top3=1))

    def test_unscorable_pair_not_counted_as_discriminated_negative(self):
        rows=[f('n','B',1,'twin_rooms'),f('p','B',2,'gallery_encounter'),f('q','A',3,'gallery_return')]
        score=lambda q,c: {} if c['id']=='n' else dict(clip=1,dino=1,geometry=.5)
        result=rank(rows,score)['gallery_return']
        self.assertEqual(result['eligible_queries'],0)
        self.assertEqual(result['omitted'],dict(unscorable_common_pairs=1,queries_without_negative=1))
        self.assertIsNone(result['negatives_per_query'])

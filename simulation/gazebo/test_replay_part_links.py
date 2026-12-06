from pathlib import Path
import sys
import unittest
from collections import Counter

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_part_links import (assignment_index, augment_baseline, exact_capture_support,
                               snapshot_for_parts, witness_purity)
from score_entities import BACKGROUND


def edge(n,a,b,active=True):
    return dict(id=n,members=[a,b],active=active,alignment_valid=True,compatible_current=True,
                state='accepted' if active else 'proposed')


class TestReplayPartLinks(unittest.TestCase):
    def test_additive_keeps_real_groups_not_prior_flags_and_wont_join_competing_neighbors(self):
        base=dict(global_entities=[dict(id='g',members=[dict(id='a'),dict(id='b')])],
                  entity_links=[edge('L','a','b'),dict(edge('stale','q','r'),compatible_current=False),
                                edge('blocked','a','x')])
        part=dict(entity_links=[edge('P','a','x'),edge('ok','u','v'),edge('p','q','x',False)])
        by_id={e['id']:e for e in augment_baseline(base,part)}
        self.assertEqual(sorted(e['id'] for e in by_id.values() if e['active']),['L','ok'])
        self.assertEqual(by_id['P']['reason'],'confirmed_endpoint_occupied')
        self.assertNotIn('stale',by_id)
        self.assertTrue(base['entity_links'][2]['active'])

    def test_exact_part_ownership_and_no_duplicate_confirmed_endpoint(self):
        f=[dict(id=n,robot_id=r,session_id='s',surfaces=[dict(local_id='1',entity_id=e)])
           for n,r,e in [('F','A','1'),('G','B','2'),('H','B','8')]]
        ids=assignment_index(f,{})
        a,b,c=[ids[(n,'1')] for n in 'FGH']
        e=edge('x',a,b);e['witness_parts']=[dict(frames=['F','G'],local_ids=['1','1'])]
        self.assertEqual(len(snapshot_for_parts('r','t',[e],f,{})['global_entities']),1)
        with self.assertRaisesRegex(ValueError,'belong'):
            snapshot_for_parts('r','t',[dict(e,members=[b,a])],f,{})
        with self.assertRaisesRegex(ValueError,'neighboring'):
            snapshot_for_parts('r','t',[e,edge('y',a,c)],f,{})

    def test_baseline_preserves_pooled_view_and_never_invents_part_correspondence(self):
        e=edge('x','a','b')
        e.update(capture_examples=[dict(frames=['f','g'])],
                 witness_surfaces={'a':{'f':['5','7']},'b':{'g':['3']}})
        self.assertEqual(list(exact_capture_support(e)),[(('f',('5','7')),('g',('3',)))])

    def test_specific_witness_points_reused_across_pairs_count_once_and_mixed_is_not_correct(self):
        e=edge('x','a','b')
        e['witness_parts']=[dict(frames=['f',g],local_ids=['1','2']) for g in ('g','h')]
        pts={('f','1'):(Counter(tank=8),8),('g','2'):(Counter(tank=5,pump=5),10),
             ('h','2'):(Counter(tank=7),7)}
        v=witness_purity(e,pts)
        self.assertEqual(v['pair_views'],dict(same_object=1,unscored=1))
        self.assertEqual(v['endpoints'][0]['labeled_points'],8)
        self.assertTrue(v['endpoints'][1]['neighbor_spill'])
        pts['g','2']=(Counter({BACKGROUND:9}),9)
        other=witness_purity(e,pts)
        self.assertEqual(other['pair_views']['different'],1)
        self.assertFalse(other['endpoints'][1]['neighbor_spill'])

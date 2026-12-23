import unittest
from collections import Counter
from unittest.mock import patch

import numpy as np

import consolidation_audit32 as audit


class ConsolidationAuditTests(unittest.TestCase):
    def test_owner_scope_and_nonvoting_masks(self):
        points = np.array([[x,y,1.] for x in range(5,13) for y in range(6,11)])
        pts = points / [50.,50.,1.]
        owners = {'A':None, 'B':None, 'M':'mask:2'}
        views = dict(J=owners, D=owners, F=owners, O=dict.fromkeys(owners, 'observer'))
        surfaces = [dict(local_id=key, entity_id=owner, quality=.9, points_camera=pts)
                    for key, owner in owners.items()]
        raw = dict(K=np.diag([50.,50.,1.]), depth=np.ones((32,32)),
                   rgb=np.full((32,32,3),64,np.uint8), surfaces=surfaces,
                   T_local_camera=np.eye(4))
        with patch.object(audit.old,'_raw',return_value=raw):
            stages,groups = audit.parts(None, dict(owners=views,aux=['M']), True)
        self.assertEqual(groups['J'],{'A':0,'B':1})
        self.assertEqual(groups['O'],{'A':0,'B':0})
        for stage,(_,peer,ids) in stages.items():
            self.assertEqual(ids,['A','B'])
            self.assertEqual(peer.owners.tolist(),list(groups[stage].values()))

    def test_aux_edges_are_separate_and_transitivity_charges_both_conflicts(self):
        initial = dict(a=0,b=0,c=1,d=2)
        groups = dict(J=initial,D=initial,F=initial,O=dict(initial,c=0))
        tree = dict(aux=['m'], links=[dict(a='c',b='a',kind='object'),
                                     dict(a='m',b='d',kind='duplicate')])
        instances = {k:'tile_atrium/terracotta_'+str(k) for k in (1,2)}
        counts = Counter()
        audit.local_counts(counts,groups,tree,dict(a=1,b=1,c=2,m=2,d=None),instances)
        self.assertEqual(counts['edges.duplicate.aux.unknown'],1)
        self.assertEqual(counts['eligible'],4)
        self.assertEqual(counts['labeled'],3)
        self.assertEqual(counts['edges.object.native.disagree'],1)
        self.assertEqual(counts['J.joined.agree'],1)
        self.assertEqual(counts['JO.added.disagree'],2)
        self.assertEqual(counts['FO.added.disagree'],2)
        self.assertEqual(counts['O.joined_distinct_pots'],2)
        self.assertEqual(counts['O.frames_joining_distinct_pots'],1)
        self.assertEqual(counts['distinct_pots.frames'],1)
        self.assertEqual(counts['distinct_pots.pairs'],2)
        self.assertEqual(counts['same_label_pairs'],1)

    def test_changes_compare_part_ids_not_cardinality_or_labels(self):
        a = np.arange(60).reshape(-1,3)
        surfaces = {('q','1'):(4,a),('t','1'):(4,a),('t','2'):(None,a+1)}
        first = [['1','1']]
        check = dict(check=1, q='q', t='t', rows=dict(J=first,D=first,F=first,O=[['1','2']]))
        rows,changes = audit.across('trial',[check],surfaces)
        self.assertEqual(changes['JO'],1)
        self.assertEqual(changes['DF'],0)
        self.assertEqual(rows['JO.added'][0]['label'],'unknown')
        self.assertEqual(rows['JO.added'][0]['geometry'],'disjoint')
        self.assertEqual(rows['JO.lost'][0]['label'],'agree')
        self.assertEqual(rows['JO.lost'][0]['geometry'],'support')
        check['rows']['O'] *= 2
        with self.assertRaises(ValueError):
            audit.across('trial',[check],surfaces)


if __name__ == '__main__':
    unittest.main()

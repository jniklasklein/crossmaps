import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import independent_audit33 as audit


class IndependentAuditTests(unittest.TestCase):
    def test_parent_changes_votes_not_discovery_or_peer_filter(self):
        points = np.array([[x,y,1.] for x in range(5,13) for y in range(6,11)])
        xyz = points / [50.,50.,1.]
        owners = {'A':None,'B':'second','M':'mask:2','C':None}
        # C is below the compact span; M is an auxiliary mask.
        positions = [xyz,xyz+[.4,0.,0.],xyz,xyz*[.01,.01,1.]+[.8,.2,0.]]
        surfaces = [dict(local_id=key,entity_id=owner,quality=.9,points_camera=p)
                    for (key,owner),p in zip(owners.items(),positions)]
        raw = dict(K=np.diag([50.,50.,1.]), depth=np.ones((64,64)),
                   rgb=np.full((64,64,3),64,np.uint8), surfaces=surfaces,
                   T_local_camera=np.eye(4))
        tree = dict(owners=dict(J=owners,O=dict(owners,A='second',M='second')),aux=['M'])
        with patch.object(audit.old,'_raw',return_value=raw):
            views = audit.parts(None,tree,True,True)
        for key in 'IN':
            local,remote,ids = views[key]
            self.assertEqual(ids,['A','B'])
            self.assertEqual([p['local_id'] for p in local.parts],['A','B','C'])
            self.assertEqual(len(remote.points),2)
        control = {}
        for key in 'JO':
            a,b,ids = views[key]
            pairs = audit.old.corr.correspond(a,b,np.eye(4)).pairs
            control[key] = [[a.parts[p.i]['local_id'],ids[p.j]] for p in pairs]
            self.assertCountEqual(control[key],[['A','A'],['B','B']])
        actual = audit.match(control,views,views,np.eye(4))
        self.assertEqual(actual['rows']['I'],actual['rows']['N'])
        self.assertEqual(actual['affinity']['I'],actual['affinity']['N'])
        self.assertNotEqual(actual['votes']['I'],actual['votes']['N'])
        self.assertGreater(actual['score']['I'],actual['score']['N'])
        with self.assertRaisesRegex(ValueError,'control assignments'):
            audit.match(dict(control,O=[]),views,views,np.eye(4))

        # A duplicated vote or an edge confined to a single group would
        # pass a discovery-only audit. Test the two sides independently.
        for a,b in [(views['I'][0],views['N'][1]),(views['N'][0],views['I'][1])]:
            report = audit.matcher.correspond(a,b,np.eye(4))
            audit.budget(a,b,report)
            full = tuple(replace(p,vote=p.affinity) for p in report.pairs)
            with self.assertRaisesRegex(ValueError,'Exceeded parent'):
                audit.budget(a,b,replace(report,pairs=full))
            with self.assertRaisesRegex(ValueError,'reinforces itself'):
                audit.budget(a,b,replace(report,agreement=1-np.eye(2)))

    def test_recovery_requires_same_check_and_both_ids(self):
        before = [['a','1'],['b','2'],['c','3']]
        after = [['a','1'],['b','4']]
        independent = [['a','1'],['b','2'],['c','5']]
        check = dict(check=7,q='q',t='t',rows=dict(J=before,O=after,I=independent,N=independent),
                     affinity=dict(I=[.9,.8,.7],N=[.9,.8,.7]),score=dict(I=.5,N=.4),
                     votes=dict(I=[.9,.8,.7],N=[.9,.8,.4]))
        checks = [check,dict(check,check=8,t='other')]
        scored = [dict(scene='drive',check=c['check'],a=a,b=b,old=True,expanded=False,
                       query=5,label='agree',geometry='disjoint' if b=='5' else 'support')
                  for c in audit.union(checks) for a,b,_,_ in c['rows']]
        rows,changes,labels = audit.compare(checks,scored)
        self.assertEqual(len(labels),2)
        self.assertEqual(len(labels[0]['rows']),5)
        self.assertEqual(set(labels[0]['rows'][0]),{'a','b','geometry','label'})
        self.assertEqual([r['b'] for r in rows['JO.recovered']],['2','2'])
        self.assertEqual([r['b'] for r in rows['JO.unrecovered']],['3','3'])
        result = audit.summarize([(rows,changes,labels,{})])
        self.assertEqual(result['fixed']['N']['ids_per_scene'],1)
        self.assertEqual(result['fixed']['N']['ids_per_check'],2)
        self.assertEqual(result['fixed']['N.novel']['geometry'],{'disjoint':2})
        self.assertEqual(changes['IN'],0)
        self.assertEqual(changes['IN.pair_votes'],2)
        self.assertEqual(changes['IN.score'],2)
        with self.assertRaisesRegex(ValueError,'Repeated camera'):
            audit.union([check,check])
        with self.assertRaisesRegex(ValueError,'Duplicate correspondence'):
            audit.compare(checks,scored+scored[:1])
        check['affinity']['N'][0] = .8
        with self.assertRaisesRegex(ValueError,'changed discovery'):
            audit.membership(check)


if __name__ == '__main__':
    unittest.main()

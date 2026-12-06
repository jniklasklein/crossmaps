import unittest
from unittest.mock import patch

import numpy as np

from collab_backend import Backend, identifier, reverified_incumbent
import collab_object_certificates as cert
import test_collab_object_certificates as fixtures


class SharedClaimTests(unittest.TestCase):
    def test_compare_competing_claim_using_its_actual_captures(self):
        b,entities=fixtures.TestObjectCertificates().fixture(ambiguous=True)
        narrow=cert._matches
        rival=('A2','B3')
        def noisy(a,z):
            row=narrow(a,z)
            if z['uid']=='B3' and row:
                # Only one weakly corroborating pair, across four actually
                # tested pairs; the stronger two captures belong to B2.
                if [a['fid'],z['fid']]!=['A1','B1']:return None
                return dict(row,score=.45,overlap=.30,coverages=[.3,.55])
            return row
        with patch.object(cert,'_matches',noisy):
            winner,=cert.object_certificates(b,entities,native_claims={rival})
            self.assertEqual(winner['members'],['A2','B2'])
            self.assertEqual(winner['weaker_native_claims'],[
                dict(members=list(rival),best_score=.45,tested_stamps=[2,2])])
            # A single usable view cannot establish that the rival lost even
            # with a near-perfect winner. An unchecked rival cannot either.
            entities['B3']['frames']=['B1']
            winner,=cert.object_certificates(b,entities,native_claims={rival})
            self.assertNotIn('weaker_native_claims',winner)
            self.assertFalse(cert.object_certificates(b,entities,native_claims={rival},pair_budget=2))

    def test_two_independent_pixel_witnesses_on_rival_are_not_overruled_by_score(self):
        b,entities=fixtures.TestObjectCertificates().fixture(ambiguous=True)
        narrow=cert._matches
        def weak_but_supported(a,z):
            w=narrow(a,z)
            return dict(w,score=.68) if w and z['uid']=='B3' else w
        with patch.object(cert,'_matches',weak_but_supported):
            winner,=cert.object_certificates(b,entities,native_claims={('A2','B3')})
        self.assertNotIn('weaker_native_claims',winner)
        self.assertFalse(cert.object_certificates(b,entities,native_claims={('A2','B3')})) # tie

    def test_preserve_manual_sensor_backed_extra_source_and_unassessed_ambiguity(self):
        entities={u:dict(robot_id=r,session_id='s') for u,r in [('A','a'),('C','a'),('B','b'),('D','c')]}
        links={'keep':{},'other':dict(members=['B','C'],confirmation_method='paired_geometry_and_appearance')}
        evidence=dict(weaker_native_claims=[dict(members=['B','C'],best_score=.42)])
        def decision(conflicts={'other'},known={'keep'},protected=set()):
            return reverified_incumbent('keep',['A','B'],evidence,conflicts,known,protected,links,entities)
        self.assertTrue(decision())
        self.assertFalse(decision(known=set()))
        self.assertFalse(decision(protected={'other'}))
        links['other']['operator_decision']=True
        self.assertFalse(decision())
        links['other']['operator_decision']=False
        links['third']=dict(links['other'],members=['B','D'])
        self.assertFalse(decision(conflicts={'other','third'}))
        evidence['weaker_native_claims'].append(dict(members=['B','D'],best_score=.42))
        self.assertFalse(decision(conflicts={'other','third'}))
        evidence['weaker_native_claims'][0]['best_score']=None
        self.assertFalse(decision()) # no measured comparison now or previously
        links['keep']['retained_over_native_claims']=['other']
        self.assertTrue(decision())
        links['other']['independently_corroborated']=True
        self.assertFalse(decision())

    def test_graph_changes_only_on_current_measurement_and_explains_manual_conflict(self):
        b=Backend(dict(shadow_mode=False,object_rgbd_certificates=True))
        def owner(uid,robot,dino):
            fid='frame'+uid
            return dict(id=uid,robot_id=robot,session_id='session',feature_space_id='space',local_id=uid,
                        points=np.array([[0.,0.,1.],[.05,0.,1.],[0.,.05,1.]]),dino=np.array(dino),clip=None,
                        witness_appearance={fid:dict(dino=np.array(dino),clip=None)},witness_surfaces={fid:[uid]})
        owners=dict(A=owner('A','left',[1,0]),B=owner('B','right',[0,1]))
        incumbent=identifier('entity_link','A','B');rival=identifier('entity_link','B','C')
        row=dict(members=['A','B'],independently_corroborated=True,
                 capture_examples=[dict(frames=[x,x+'b'],median_residual_m=[.02,.02]) for x in ('a1','a2')])
        def groups():
            return [sorted(m['id'] for m in g['members']) for g in b._entity_cache if len(g['members'])>1]
        with patch.object(b,'_entity_evidence',return_value=owners),patch.object(
                b,'_paired_witness',return_value=([('frameB','frameC',.6)],True)),patch(
                'collab_backend.object_certificates',return_value=[row]) as matcher:
            b._update_entities()
            self.assertEqual(groups(),[['A','B']])
            owners['C']=owner('C','left',[0,1])
            row['weaker_native_claims']=[dict(members=['B','C'],best_score=.45,tested_stamps=[3,4])]
            b._update_entities()
            self.assertEqual(groups(),[['A','B']])
            self.assertEqual(b.entity_links[rival]['competing_link_ids'],[incumbent])
            self.assertFalse(b.entity_links[rival]['compatible_current'])
            self.assertEqual(b.entity_links[incumbent]['retained_over_native_claims'],[rival])
            # Operator precedence blocks automatic replacement. Expose why;
            # preserving an accepted history is NOT current membership.
            b.entity_links[rival]['operator_decision']=True
            b._update_entities()
            self.assertEqual(groups(),[['B','C']])
            self.assertIn('operator accepted',b.entity_links[incumbent]['reason'])
            self.assertEqual(b.entity_links[incumbent]['competing_link_ids'],[rival])
            self.assertNotIn('retained_over_native_claims',b.entity_links[incumbent])
            b.entity_links[rival].pop('operator_decision')
            matcher.return_value=[]
            b._update_entities()
            self.assertEqual(groups(),[['B','C']])
            self.assertFalse(b.entity_links[incumbent]['compatible_current'])
            self.assertNotIn('competing_link_ids',b.entity_links[incumbent])

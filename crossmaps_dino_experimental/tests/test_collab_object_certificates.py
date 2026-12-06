import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import collab_object_certificates as cert
from collab_object_certificates import object_certificates, _pixels


class TestObjectCertificates(unittest.TestCase):
    def fixture(self, offset=0., *, ambiguous=False, same_capture=False):
        grid=np.mgrid[-.12:.121:.035,-.1:.101:.035].reshape(2,-1).T
        cloud=np.column_stack((grid,np.ones(len(grid))))
        k=np.array([[120.,0,48],[0,120.,32],[0,0,1.]])
        img=np.full((64,96,3),80,np.uint8); dep=np.ones(img.shape[:2],np.float32)
        sessions={'A':'sa','B':'sb'}
        b=SimpleNamespace(robots={r:r for r in sessions},sessions={r:{'session_id':s} for r,s in sessions.items()},
                          submaps={'M':dict(aligned=True,T_world_submap=np.eye(4))},keyframes={},
                          _distinct_views=lambda a,c: a['stamp_ns']!=c['stamp_ns'])
        es={}
        for r,session in sessions.items():
            for n in (1,2):
                frame_id=r+str(n)
                p=np.eye(4); p[0,3]=n*.02
                cam=cloud+[(offset if r=='B' else 0.)-p[0,3],0.,0.]
                surfaces=[]
                for eid in (['B2','B3'] if r=='B' and ambiguous else [r+'2']):
                    s=dict(local_id='part'+eid,entity_id=eid,quality=.9,points_camera=cam,
                           dino=np.array([1.,0.]) if r=='A' else np.array([0.,1.]),
                           capture_dino=np.array([1.,0.]),clip=np.array([1.,0.]))
                    surfaces.append(s)
                    e=es.setdefault(eid,dict(local_id=eid,robot_id=r,session_id=session,feature_space_id='space',frames=[]))
                    e['frames'].append(frame_id)
                b.keyframes[frame_id]=dict(id=frame_id,stamp_ns=1 if same_capture else n,submap_id='M',surfaces=surfaces,
                                           rgb=img,depth=dep,K=k,T_submap_camera=p)
        return b,es

    def test_uses_current_capture_appearance_and_direct_local_owners(self):
        b,es=self.fixture()
        rows=object_certificates(b,es)
        self.assertEqual(len(rows),1)
        self.assertEqual(rows[0]['members'],['A2','B2'])
        self.assertEqual(len(rows[0]['capture_examples']),2)
        self.assertIn('partB2',next(iter(rows[0]['witness_surfaces']['B2'].values())))
        for f in b.keyframes.values():
            for s in f['surfaces']:s['entity_id']=None
        self.assertFalse(object_certificates(b,es))

    def test_confirmed_separation_needs_both_directions_on_both_pairs(self):
        b,es=self.fixture()
        for fid,f in b.keyframes.items():
            if fid.startswith('B'):
                f['surfaces'][0]['points_camera'][:,2]+=.055
                f['depth']=f['depth']+.055
        self.assertEqual(len(object_certificates(b,es)),1)
        b.config=dict(object_residual_guard=True)
        self.assertEqual(object_certificates(b,es),[])
        self.assertFalse(cert._peer_disagrees([.2,.2,.32,.34]))
        self.assertFalse(cert._peer_disagrees([.1,None,.1,.1]))
        self.assertFalse(cert.separated_witnesses([{'median_residual_m':[.5,.5]},{'median_residual_m':[.5,.039]}]))
        b,es=self.fixture();b.config=dict(object_residual_guard=True)
        self.assertEqual(len(object_certificates(b,es)),1)

    def test_same_colored_neighbor_competition_and_partial_budget_fail_closed(self):
        self.assertFalse(object_certificates(*self.fixture(offset=.23)))
        self.assertFalse(object_certificates(*self.fixture(ambiguous=True)))
        self.assertFalse(object_certificates(*self.fixture(ambiguous=True),pair_budget=2))

    def test_selected_witness_residuals_are_directed_and_in_meters(self):
        b,es=self.fixture()
        # B samples an interleaved subset of A: B-to-A is zero, but A-to-B is not.
        for n in (1,2):
            s=b.keyframes['B'+str(n)]['surfaces'][0]
            s['points_camera']=s['points_camera'][::3]
        result,=object_certificates(b,es)
        self.assertEqual(len(result['capture_examples']),2)
        for w in result['capture_examples']:
            self.assertEqual([fid[0] for fid in w['frames']],['A','B'])
            np.testing.assert_allclose(w['median_residual_m'],[.035,0.],atol=1e-6)

    @staticmethod
    def add_mask(b,es,r,nums=(1,2)):
        uid=r+'-mask'; local='mask:9'
        es[uid]=dict(es[r+'2'],local_id=local,frames=[])
        for n in nums:
            f=b.keyframes[r+str(n)]
            f['surfaces'].append(dict(f['surfaces'][0],entity_id=local,local_id='maskseg:9'))
            es[uid]['frames'].append(f['id'])

    def test_two_measured_duplicate_masks_do_not_block_or_duplicate_independent_native_link(self):
        b,es=self.fixture()
        self.add_mask(b,es,'A');self.add_mask(b,es,'B')
        rows=object_certificates(b,es)
        self.assertEqual([p['members'] for p in rows],[['A2','B2']])
        self.assertEqual(len(rows[0]['capture_examples']),2)
        self.assertFalse(any('mask' in s for w in rows[0]['witness_surfaces'].values()
                             for parts in w.values() for s in parts))
        # Native preference alone is not an acceptance gate.
        b._distinct_views=lambda *args:False
        self.assertFalse(object_certificates(b,es))

    def test_single_coobservation_or_later_neighbor_disagreement_remains_a_rival(self):
        b,es=self.fixture()
        self.add_mask(b,es,'B',nums=(1,))
        self.assertFalse(object_certificates(b,es))
        b,es=self.fixture()
        self.add_mask(b,es,'B')
        f=b.keyframes['B1'];n,m=f['surfaces']
        far=dict(m,points_camera=m['points_camera']+[.35,0,0])
        b.keyframes['B3']=dict(f,id='B3',stamp_ns=3,surfaces=[n,far])
        es['B2']['frames'].append('B3')
        es['B-mask']['frames'].append('B3')
        self.assertFalse(object_certificates(b,es))

    def test_density_asymmetry_needs_repeated_current_appearance_not_just_memory(self):
        uv=np.mgrid[-.12:.121:.03,-.12:.121:.03].reshape(2,-1).T
        common=np.column_stack((uv,np.ones(len(uv))))
        native=np.vstack((common,common[:16]+[.7,0,0]))
        mask=np.vstack((common,common[:5]-[.7,0,0]))
        def obs(points,n):
            return dict(pts=points,cols=np.zeros_like(points),fid=str(n),frame={'stamp_ns':n},
                        mem=np.array([1.,0.]),dino=np.array([1.,0.]))
        ns=[obs(native,n) for n in (1,2)];ms=[obs(mask,n) for n in (1,2)]
        self.assertTrue(cert._duplicate_patch(ns,ms))
        # 81/97 versus 81/86 spatial support alone must not dismiss the rival.
        ms[1]['dino']=None
        self.assertFalse(cert._duplicate_patch(ns,ms))
        ms[1]['dino']=np.array([1.,0.]);ms[1]['cols']+=100
        self.assertFalse(cert._duplicate_patch(ns,ms))

    def crowded_fixture(self, *, bridge=False):
        b,es=self.fixture()
        for r in ('A','B'):
            for n in (1,2):
                original=b.keyframes[r+str(n)]
                fid='crowd-'+original['id']
                pose=original['T_submap_camera'].copy();pose[0,3]+=8
                labels=['00-'+r+str(i) for i in range(6)]
                if bridge and r=='A':labels.append('A2')
                surfaces=[]
                for uid in labels:
                    surfaces.append(dict(original['surfaces'][0],entity_id=uid,local_id='part'+uid))
                    e=es.setdefault(uid,dict(es[r+'2'],local_id=uid,frames=[]))
                    e['frames'].append(fid)
                b.keyframes[fid]=dict(original,id=fid,T_submap_camera=pose,surfaces=surfaces)
        return b,es

    def test_crowded_room_cannot_starve_unrelated_pair(self):
        b,es=self.crowded_fixture()
        # 6x6 rival tracks x 4 capture pairs in the crowded room. The single
        # cheap pair has 4 comparisons. Crowded IDs even sort ahead of it.
        for order in (es,dict(reversed(list(es.items())))):
            with patch.object(cert,'_matches',wraps=cert._matches) as narrow:
                rows=object_certificates(b,order,pair_budget=4)
            self.assertEqual([p['members'] for p in rows],[['A2','B2']])
            self.assertEqual(narrow.call_count,4)
        with patch.object(cert,'_matches',wraps=cert._matches) as narrow:
            self.assertFalse(object_certificates(b,es,pair_budget=3))
        self.assertEqual(narrow.call_count,0)

    def test_track_seen_in_both_rooms_cannot_bypass_unchecked_rivals(self):
        for b,es in (self.fixture(ambiguous=True),self.crowded_fixture(bridge=True)):
            with patch.object(cert,'_matches',wraps=cert._matches) as narrow:
                self.assertFalse(object_certificates(b,es,pair_budget=4))
            self.assertEqual(narrow.call_count,0)

    def test_impossible_near_rival_does_not_spend_the_narrow_budget(self):
        # Same 60 cm broad neighborhood; a rival decisively fails a preexisting
        # mandatory gate. The old center-only scheduler discarded all 8 rows,
        # including the valid 4. Do not use a new acceptance threshold here.
        for change in ('gap','descriptor','semantic'):
            with self.subTest(change=change):
                b,es=self.fixture(ambiguous=True)
                for n in (1,2):
                    rival=b.keyframes['B'+str(n)]['surfaces'][1]
                    if change=='gap':rival['points_camera']=rival['points_camera']+[.38,0.,0.]
                    if change=='descriptor':rival['capture_dino']=np.array([0.,1.])
                    if change=='semantic':rival['clip']=np.array([0.,1.])
                with patch.object(cert,'_matches',wraps=cert._matches) as narrow:
                    result=object_certificates(b,es,pair_budget=4)
                self.assertEqual(narrow.call_count,4)
                self.assertEqual([r['members'] for r in result],[['A2','B2']])
                self.assertEqual(result,object_certificates(b,es,pair_budget=1200))

    def test_memory_fallback_and_missing_clip_still_compete(self):
        b,es=self.fixture(ambiguous=True)
        for n in (1,2):
            rival=b.keyframes['B'+str(n)]['surfaces'][1]
            rival.update(capture_dino=None,dino=np.array([1.,0.]),clip=None)
        self.assertFalse(object_certificates(b,es,pair_budget=4))
        self.assertFalse(object_certificates(b,es,pair_budget=8))

    def test_independent_captures_and_current_alignment_required(self):
        self.assertFalse(object_certificates(*self.fixture(same_capture=True)))
        b,es=self.fixture();b._distinct_views=lambda *args:False
        self.assertFalse(object_certificates(b,es))
        b,es=self.fixture();b.submaps['M']['aligned']=False
        self.assertFalse(object_certificates(b,es))
        b,es=self.fixture();b.sessions['A']['session_id']='replacement'
        self.assertFalse(object_certificates(b,es))
        b,es=self.fixture();es['B2']['feature_space_id']='incompatible'
        self.assertFalse(object_certificates(b,es))

    def test_projection_samples_measured_depth_not_just_a_matching_pixel(self):
        b,es=self.fixture(); f=b.keyframes['A1']; p=np.eye(4)
        ok,_=_pixels(np.array([[0.,0.,1.],[0.,0.,1.3],[50.,50.,1.],[0.,0.,-1.]]),
                     p,f['K'],f['depth'],f['rgb'],tolerance=.075)
        self.assertEqual(ok.tolist(),[True,False,False,False])
        b.keyframes['B1']['rgb']=np.full_like(f['rgb'],255)
        b.keyframes['B2']['rgb']=b.keyframes['B1']['rgb']
        self.assertFalse(object_certificates(b,es))

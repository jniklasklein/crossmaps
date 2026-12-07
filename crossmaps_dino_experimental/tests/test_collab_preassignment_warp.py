import unittest

import numpy as np

from collab_preassignment_warp import PreassignmentWarp


class PreassignmentTests(unittest.TestCase):
    def setUp(self):
        y,x = np.indices((32,32))
        self.u,self.v = x.ravel(),y.ravel()
        self.a=(x>=4)&(x<10)&(y>=6)&(y<13)
        self.b=(x>=12)&(x<18)&(y>=6)&(y<13)
        self.seeds=np.where(self.a,42,np.where(self.b,17,0)).ravel()
        self.k=np.array([[20.,0,16],[0,20.,16],[0,0,1.]])
        self.z=np.ones((32,32),dtype=np.float32)
        self.t=np.eye(4)
        self.w=PreassignmentWarp(step=1)
        self.w.begin(self.z,self.k,self.t,100_000_000,'cal')
        self.w.commit(self.u,self.v,self.seeds)

    def match(self, masks, *, z=None, stamp=400_000_000, cal='cal', current=None, reserved=(), accept=True):
        self.w.begin(self.z if z is None else z,self.k,self.t,stamp,cal)
        rows=[(int(m.sum()),i,np.flatnonzero(m)) for i,m in enumerate(masks)]
        raw=np.zeros_like(self.seeds) if current is None else current
        return self.w.proposals(rows,self.u,self.v,raw,set(reserved),lambda s,i:accept)

    def test_neighboring_identical_appearance_different_owners(self):
        self.assertEqual(self.match([self.a,self.b]),{0:42,1:17})

    def test_one_mask_hiding_boundary_vetoes_both_owners(self):
        self.assertEqual(self.match([self.a|self.b]),{})
        self.assertEqual(self.w.counts['mixed_prior_veto'],1)

    def test_current_opposing_ownership_not_overridden(self):
        self.assertEqual(self.match([self.a,self.b],current=np.where(self.a,99,0).ravel()),{1:17})

    def test_covisible_distinct_masks_contesting_one_prior_abstain(self):
        # Two abutting halves of a previous single observation have similarly
        # good spatial overlap. Neither may inherit the ID by arbitrary order.
        l=self.a & (self.u.reshape(self.a.shape)<7)
        r=self.a & ~l
        # Keep the contour coverage threshold but make the footprints mirror
        # halves (>=32% reciprocal support each).
        self.w.prev=(*self.w.prev[:-1],self.a.astype(np.int32)*42)
        self.assertEqual(self.match([l,r]),{})
        self.assertEqual(self.w.counts['disjoint_mask_veto'],1)

    def test_prior_is_proposal_only_and_not_reused_without_measurement(self):
        self.assertEqual(self.match([self.a,self.b],reserved=[42]),{1:17})
        self.w.commit(self.u,self.v,np.zeros_like(self.seeds))
        self.assertEqual(self.match([self.a,self.b],stamp=700_000_000),{})

    def test_depth_and_dino_disagreement_cannot_continue_owner(self):
        z=self.z.copy()
        z[self.a]=.6
        self.assertEqual(self.match([self.a,self.b],z=z),{1:17})
        self.setUp()
        self.assertFalse(self.match([self.a,self.b],accept=False))

    def test_stale_gap_and_calibration_reset(self):
        for kwargs in (dict(stamp=3_000_000_000),dict(cal='different')):
            with self.subTest(kwargs=kwargs):
                self.setUp()
                self.assertEqual(self.match([self.a],**kwargs),{})
                self.assertEqual(self.w.counts['resets'],1)

    def test_native_fusion_recovers_two_seed_segments_when_other_matchers_abstain(self):
        from test_node_identity_integration import make_node, observation
        node=make_node()
        node.params.update(segment_temporal_consensus=False,segment_mask_interior_px=0)
        node.external_inputs=True
        y,x=np.indices((12,28))
        masks=[(x>=2)&(x<9)&(y<8),(x>=15)&(x<22)&(y<8)]
        native=observation(1,width=28,height=12,masks=masks)
        self.assertTrue(node.apply_semantic_result(native,'test'))
        ids=np.asarray(node.last_observation_point_segments)
        hits=[set(ids[m.ravel()]) for m in masks]
        self.assertEqual([len(s) for s in hits],[1,1])
        self.assertTrue(hits[0].isdisjoint(hits[1]))
        z=np.full((12,28),.525,np.float32)
        prior=PreassignmentWarp(step=1)
        prior.begin(z,self.k,self.t,100_000_000,'cal')
        prior.commit(native['uu'],native['vv'],ids)
        # A controlled retrieval miss: geometry and the final native voxel
        # conflict veto are unchanged, only the usual candidate sources abstain.
        node.build_projected_segment_id_context=lambda *_:None
        node.match_segment_observations=lambda *a,**kw:({},{})
        frame=observation(2,width=28,height=12,masks=masks)
        frame['preassignment_warp']=prior.begin(z,self.k,self.t,400_000_000,'cal')
        node.now=2.
        self.assertTrue(node.apply_semantic_result(frame,'test'))
        self.assertEqual(prior.counts['changed_allocations'],2)
        np.testing.assert_array_equal(node.last_observation_point_segments,ids)

    def compact_run(self, *, motion=True, relief=True, masks=None):
        state=PreassignmentWarp(step=1)
        z=np.where(self.a|self.b,1.,2. if relief else 1.).astype(np.float32)
        masks=[self.a,self.b] if masks is None else masks
        certs=[]
        for i in range(6):
            t=self.t.copy();t[0,3]=.014*i if motion else 0
            state.begin(z,self.k,t,i*300_000_000,'cal')
            certs.append(state.compact_witnesses(masks,self.u,self.v,self.seeds,
                          np.ones((len(masks),2)),np.ones(len(masks)),{17,42}))
            state.commit(self.u,self.v,self.seeds)
        return certs

    def test_compact_cert_requires_distinct_clean_measured_neighbors_and_changed_view(self):
        hits=self.compact_run()
        self.assertTrue(all(not v for v in hits[:3]))
        self.assertEqual(set(hits[-1]),{17,42})
        for kwargs in (dict(motion=False),dict(relief=False),dict(masks=[self.a|self.b])):
            with self.subTest(kwargs=str(kwargs)[:30]):
                self.assertFalse(any(self.compact_run(**kwargs)))

    def test_compact_birth_vetoes_one_contaminated_sid_claimed_by_two_separate_masks(self):
        self.seeds=np.where(self.a|self.b,42,0).ravel()
        self.assertFalse(any(self.compact_run()))
        # Two alternative masks on the *same* surface are not two witnesses.
        self.assertEqual(self.compact_run(masks=[self.a,self.a])[-1],{42:5})

    def test_compact_birth_is_only_a_birth_never_joins_existing_or_overrides_detach(self):
        from identity_graph import IdentityConfig, PersistentEntities
        mem=PersistentEntities(IdentityConfig(min_overlap_voxels=8,birth_observations=3))
        def part(v,cert):
            return dict(support={(v,0,0),(v,1,0)},dino=(1.,0.),compact_birth_witnesses=cert)
        segments={1:part(0,4),2:part(1,4),3:part(2,0),4:part(3,4)}
        mem.split_exclusions[4]=99
        mem.update(1,1.,segments,{1,2,3,4})
        self.assertEqual(set(mem.segment_entity),{1,2})
        self.assertNotEqual(mem.segment_entity[1],mem.segment_entity[2])
        self.assertTrue(all(r['reason']=='compact_multiview_birth' for r in mem.lineage))
        segments[5]=part(0,12)
        mem.update(2,2.,segments,{1,2,3,4,5})
        self.assertNotIn(5,mem.segment_entity)

    def test_scoped_region_splits_only_measured_sites_and_expires_on_loss(self):
        state=PreassignmentWarp(step=1)
        masks=[self.a,self.b];z=np.where(self.a|self.b,1.,2.).astype(np.float32)
        xyz=np.stack([(self.u-16)/20,(self.v-16)/20,np.ones(len(self.v))],axis=1).astype(np.float32)
        src=[dict(local_id=str(sid),entity_id=None,points_camera=xyz[self.seeds==sid]) for sid in (42,17)]
        def replay(i,possible):
            t=self.t.copy();t[0,3]=.014*i
            state.begin(z,self.k,t,i*300_000_000,'cal')
            raw,pairs,regions=state.footprints(src,[dict(local_ids=['42','17'])],masks,self.u,self.v,
                self.seeds,np.ones((2,2)),np.eye(2),np.ones(2),possible,z)
            state.commit(self.u,self.v,self.seeds)
            return raw,pairs,regions
        for i in range(6):out,pairs,regions=replay(i,{17,42})
        self.assertEqual(len(regions),2)
        self.assertFalse(pairs)
        self.assertFalse(np.any(regions[0][1]&regions[1][1]))
        for row in out:
            if row['entity_id']:
                self.assertTrue(row['entity_id'].startswith('mask:warp:'))
                overlap={tuple(p) for b in out if b['entity_id'] is None for p in b['points_camera']}
                self.assertFalse(set(map(tuple,row['points_camera'])) & overlap)
        ids={e for e,_ in regions}
        self.assertFalse(replay(6,set())[2])
        for i in range(7,13):_,_,regions=replay(i,{17,42})
        self.assertTrue(ids.isdisjoint(e for e,_ in regions))

    def test_scoped_projection_preserves_signed_ids_and_abstains_on_competition(self):
        from collab_shared_projection import _freeze,add_scoped_footprints
        raw=np.array([[0,27,-4,-1,0]],np.int32)
        f=_freeze('a','s',0,0,np.zeros((1,5,3),np.uint8),raw)
        a=np.array([[1,1,1,0,1]],bool);b=np.array([[0,0,1,1,1]],bool)
        out=add_scoped_footprints(f,[('mask:warp:1',a),('mask:warp:2',b)],raw.shape)
        def name(x):
            return out.local_ids[abs(x)-1 if x>0 else abs(x)-2]
        self.assertEqual(name(out.owners[0,0]),'mask:warp:1')
        self.assertEqual(name(out.owners[0,1]),'27')
        self.assertLess(out.owners[0,2],-1);self.assertEqual(name(out.owners[0,2]),'3')
        self.assertEqual(name(out.owners[0,3]),'mask:warp:2')
        self.assertEqual(out.owners[0,4],-1)
        np.testing.assert_array_equal(f.owners,raw)

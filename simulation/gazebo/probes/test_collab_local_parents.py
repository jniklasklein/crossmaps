import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_local_parents import LocalPartParents


class LocalParentTest(unittest.TestCase):
    def frame(self, t, x=0., mode="parts", *, ids=("first","second")):
        # Lateral camera move counter-shifts the image while world surfaces stay put.
        h,w,f=72,120,100.
        z=np.full((h,w),1.8,np.float32)
        regions=[]
        shift=round(-x*f)
        for col in (42,54):
            mask=np.zeros(z.shape,bool)
            mask[24:44,col+shift:col+shift+12]=True
            regions.append(mask)
        if mode in ("neighbors","background_gap","occlusion"):
            regions[1]=np.roll(regions[1],5,axis=1)
        m1,m2=regions
        z[m1|m2]=1.
        if mode=="flat":
            z[:]=1.
        own=np.zeros(z.shape,np.int32)
        own[m1]=1;own[m2]=2
        if mode in ("old","new","uncertain"):
            own[m1|m2]={"old":1,"new":2,"uncertain":-2}[mode]
        if mode=="occlusion":
            z[:]=.8;own[:]=0
        K=np.array([[f,0,w/2],[0,f,h/2],[0,0,1.]])
        pose=np.eye(4);pose[0,3]=x
        masks=[m1,m2] if mode=="neighbors" else [m1|m2]
        return dict(stamp=t*1000000000, depth=z, K=K, pose=pose, owners=own,
                    local_ids=ids,masks=masks,step=1,calibration="c")

    def test_complementary_parts_require_two_independent_enclosing_views(self):
        for confidence in (False,True):
            layer=LocalPartParents(confidence=confidence)
            prev=self.frame(1)
            orig=[a.copy() for a in (prev["depth"],prev["owners"],prev["masks"][0],prev["pose"])]
            self.assertEqual(layer.observe(**prev),{})
            self.assertEqual(layer.observe(**self.frame(2,.01)),{})
            self.assertEqual(layer.observe(**self.frame(3,.08)),{"second":"first"})
            for old,new in zip(orig,(prev["depth"],prev["owners"],prev["masks"][0],prev["pose"])):
                self.assertTrue(np.array_equal(old,new))
            self.assertEqual(layer.diagnostics["distinct_view_votes"],1)

    def test_ownership_switch_preserves_first_observed_name_not_lexical_minimum(self):
        l=LocalPartParents()
        self.assertEqual(l.observe(**self.frame(1,mode="old",ids=("z","a"))),{})
        self.assertEqual(l.observe(**self.frame(2,.08,"new",ids=("z","a"))),{"a":"z"})
        l.reset_continuity()
        self.assertEqual(l.observe(**self.frame(3,.08,"new",ids=("z","a"))),{})

    def test_measured_neighbours_never_link_even_with_one_union_proposal(self):
        for source in ("neighbors","background_gap"):
            l=LocalPartParents()
            for i,x in enumerate((0,.06,.12),1):
                self.assertEqual(l.observe(**self.frame(i,x,source)),{})
            self.assertGreaterEqual(l.diagnostics["cannot_links"],1)

    def test_later_separation_retracts_but_an_occlusion_is_not_a_split(self):
        l=LocalPartParents()
        l.observe(**self.frame(1))
        self.assertEqual(l.observe(**self.frame(2,.08)),{"second":"first"})
        self.assertEqual(l.observe(**self.frame(3,.09,"occlusion")),{})
        self.assertEqual(l.aliases,{"second":"first"})
        self.assertEqual(l.alias_masks,{})
        self.assertEqual(l.observe(**self.frame(4,.10,"neighbors")),{})
        self.assertEqual(l.observe(**self.frame(5,.17)),{})

    def test_flat_paint_and_unknown_owners_do_not_generate_object_evidence(self):
        for mode in ("flat","uncertain"):
            l=LocalPartParents()
            for i,x in enumerate((0,.06,.12),1):
                self.assertEqual(l.observe(**self.frame(i,x,mode)),{})
            self.assertEqual(len(l.tracks),0)

    def test_native_numeric_slots_calibration_reset_and_old_frames(self):
        l=LocalPartParents()
        l.observe(**self.frame(1,ids=()))
        self.assertEqual(l.observe(**self.frame(2,.08,ids=())),{"2":"1"})
        self.assertEqual(l.observe(**self.frame(1,ids=())),{})
        p=self.frame(3,.16,ids=())
        p["calibration"]="new"
        self.assertEqual(l.observe(**p),{})
        self.assertEqual(l.diagnostics["distinct_view_votes"],0)

    def test_appearance_can_veto_but_cannot_rescue_wrong_geometry(self):
        l=LocalPartParents()
        p=self.frame(1,mode="old")
        p["surfaces"]=[dict(entity_id="first",capture_dino=[1.,0.])]
        l.observe(**p)
        q=self.frame(2,.08,"new")
        q["surfaces"]=[dict(entity_id="second",capture_dino=[-1.,0.])]
        self.assertEqual(l.observe(**q),{})
        r=self.frame(3,.16,"new")
        r["pose"][1,3]=1.2
        r["surfaces"]=[dict(entity_id="second",capture_dino=[1.,0.])]
        self.assertEqual(l.observe(**r),{})

    def test_unknown_owner_slots_omitted_and_registry_is_bounded(self):
        l=LocalPartParents(max_tracks=2)
        for i in range(12):
            p=self.frame(i+1,mode="old",ids=("one",))
            p["pose"][1,3]=i*.8
            if i==0:
                p["owners"][p["owners"]>0]=2147483647
            self.assertEqual(l.observe(**p),{})
            self.assertLessEqual(len(l.tracks),2)

    def test_scoped_render_never_follows_the_child_outside_current_silhouette(self):
        l=LocalPartParents()
        l.observe(**self.frame(1))
        p=self.frame(2,.08)
        p["owners"][15:18,80:84]=2  # same local child elsewhere in this image
        self.assertEqual(l.observe(**p),{"second":"first"})
        measured=l.alias_masks["second"]
        self.assertTrue(measured.any())
        self.assertFalse(measured[15:18,80:84].any())
        self.assertTrue(np.all(p["owners"][measured]==2))
        # Child now belongs to a different object, original root remains.
        q=self.frame(3,.12)
        q["owners"][q["owners"]==2]=1
        q["owners"][10:20,80:95]=2
        self.assertEqual(l.observe(**q),{})
        self.assertEqual(l.aliases,{"second":"first"})  # reversible latent hypothesis

    def test_anchored_parent_visible_on_another_surface_blocks_scope(self):
        l=LocalPartParents()
        l.observe(**self.frame(1,mode="old"))
        self.assertEqual(l.observe(**self.frame(2,.08,"new")),{"second":"first"})
        p=self.frame(3,.16,"new")
        p["owners"][4:12,90:100]=1
        self.assertEqual(l.observe(**p),{})
        self.assertFalse(l.alias_masks)

    def test_depth_recall_needs_new_positive_measurements_at_certified_3d_sites(self):
        l=LocalPartParents(render_scope="depth")
        l.observe(**self.frame(1,mode="old"))
        l.observe(**self.frame(2,.08,"new"))
        p=self.frame(3,.16,"new")
        p["masks"]=[]   # no current enclosing silhouette
        p["owners"][6:9,82:85]=2   # same number at a misplaced small patch
        self.assertEqual(l.observe(**p),{"second":"first"})
        self.assertFalse(l.alias_masks["second"][6:9,82:85].any())
        self.assertTrue(np.all(p["owners"][l.alias_masks["second"]]==2))
        q=self.frame(4,.18,"new")
        q["masks"]=[]
        q["depth"][q["owners"]==2]=1.7  # same pixels but clear depth contradiction
        self.assertEqual(l.observe(**q),{})
        r=self.frame(5,.18,"new")
        r["masks"]=[]
        r["owners"][r["owners"]==2]=-3  # uncertain native IDs cannot lend support
        self.assertEqual(l.observe(**r),{})

    def test_depth_recall_cannot_handle_coincident_child_with_displaced_root(self):
        l=LocalPartParents(render_scope="depth")
        l.observe(**self.frame(1,mode="old"))
        l.observe(**self.frame(2,.08,"new"))
        p=self.frame(3,.16,"new")
        p["masks"]=[]
        p["owners"][10:20,80:95]=1
        self.assertEqual(l.observe(**p),{})

    def test_confidence_can_withhold_but_never_manufacture_a_parent(self):
        # A shallow foreground step exists on just one side of the silhouette.
        # The geometric eligibility test is met, but weak appearance plus rim
        # support is not reliable enough to endorse the optional weighted arm.
        for enabled in (False,True):
            l=LocalPartParents(confidence=enabled)
            for i,(dx,mode,n,desc) in enumerate(((0,"old","first",[1.,0.]),
                    (.08,"new","second",[.64,.768])),1):
                p=self.frame(i,dx,mode)
                edge=np.nonzero(p["masks"][0])[1].max()
                p["depth"][:]=1.
                p["depth"][:,edge+1:]=1.8
                p["surfaces"]=[dict(entity_id=n,capture_dino=desc)]
                result=l.observe(**p)
            self.assertEqual(result,{} if enabled else {"second":"first"})
            self.assertEqual(l.diagnostics["quality_rejected"],int(enabled))


if __name__=="__main__":
    unittest.main()

import unittest
import numpy as np

from collab_projective_evidence import View,depth_opening,refine,witnesses


class ProjectiveEvidenceTests(unittest.TestCase):
    H,W=33,65
    K=np.array([[65,0,32],[0,65,16],[0,0,1]],float)

    def view(self,key,x=0.,code=1,z=2.,rover='A',local=False,color=100,seed=True):
        depth=np.broadcast_to(np.float32(z),(self.H,self.W)).copy()
        ids=np.broadcast_to(np.int16(code),depth.shape).copy()
        rgb=np.full((*depth.shape,3),color,np.uint8)
        y,u=np.indices(depth.shape);sel=(u%2==0)&(y%2==0)
        xyz=np.stack(((u-32)*depth/65,(y-16)*depth/65,depth),axis=-1)
        seeds={int(i):xyz[sel&(ids==i)] for i in np.unique(ids) if i>0} if seed else {}
        pose=np.eye(4);pose[0,3]=x
        return View.measured(key,rover,pose,self.K,depth,rgb,ids,np.full(ids.shape,local),seeds)

    def test_correction_requires_independent_views_not_more_frames(self):
        q=self.view('query',code=0);l=self.view('left',-.2);r=self.view('right',.2,rover='B')
        self.assertEqual(refine(q,[l,self.view('repeat',-.2,rover='B')])[16,32],0)
        c=self.view('third',.4)
        self.assertEqual(refine(q,[l,r])[16,32],0) # blind addition needs three
        self.assertEqual(refine(q,[l,r,c],require_peer=True)[16,32],1)
        self.assertEqual(refine(q,[q,l])[16,32],0)
        self.assertEqual(refine(q,[l,self.view('right',.2)],require_peer=True)[16,32],0)
        self.assertEqual(refine(q,[l])[16,32],0) # withdraw/rebuild, not cumulative counts
        self.assertEqual(q.native[16,32],0)

    def test_visible_object_requires_target_support_on_both_sides_of_gap(self):
        ids=np.ones((self.H,self.W),np.int16);ids[:,32]=0;ids[:,:12]=0
        q=self.view('q',code=ids);a=self.view('a',-.2);b=self.view('b',.2)
        filled=refine(q,[a,b])
        self.assertEqual(filled[16,32],1)
        self.assertEqual(filled[16,10],0) # cannot grow over a neighbouring boundary
        protected=View.measured('q','A',q.pose,q.K,q.depth,q.rgb,q.native,contested=(ids==0))
        self.assertEqual(refine(protected,[a,b])[16,32],0)
        with self.assertRaises(ValueError):q.native[16,32]=1

    def test_confident_neighbour_occlusion_color_and_missing_seed_veto(self):
        q=self.view('q',code=0);a=self.view('a',-.2);b=self.view('b',.2)
        for other in (self.view('r',.2,z=1.7),self.view('r',.2,code=2),
                      self.view('r',.2,color=150),self.view('r',.2,seed=False)):
            with self.subTest(other=other.key):
                self.assertEqual(refine(q,[a,other])[16,32],0)
        self.assertEqual(refine(q,[a,b,self.view('third',.4,code=2)])[16,32],0)
        self.assertEqual(refine(self.view('q',code=0,local=True),[a,b])[16,32],0)
        self.assertEqual(refine(self.view('q',code=2),[a,b,self.view('c',.4)])[16,32],2)
        self.assertEqual(refine(self.view('q',code=0,z=0),[a,b]).max(),0)

    def test_only_same_mask_foreground_on_both_sides_marks_an_opening(self):
        z=np.full((self.H,self.W),2.,np.float32);lab=np.zeros(z.shape,np.int16)
        lab[12:21,28:37]=1;z[12:21,30]=1.7;z[12:21,34]=1.7
        self.assertTrue(depth_opening(z,lab,self.K)[16,32])
        lab[:,30]=2
        self.assertFalse(depth_opening(z,lab,self.K)[16,32])

    def test_inconsistent_source_pose_and_camera_rejected(self):
        a=self.view('a');bad=a.pose.copy();bad[0,0]=-1
        with self.assertRaises(ValueError):
            View.measured('q','a',bad,a.K,a.depth,a.rgb,a.native)
        with self.assertRaises(ValueError):witnesses(a,[],limit=100)

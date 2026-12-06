"""Dense observation proposal + oracle separation regression checks (no ROS)."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from replay_dense_observations import CACHE_BYTES, RUN_BYTES, MAX_MASKS, STRIDE, _components, predict, check_budget
from replay_dense_semantics import project
from replay_dense_enclosures import enclosure_candidate,make_parents
from route_dense_predictions import requests, route
from score_dense_observations import mask_matches


class DenseObservations(unittest.TestCase):
    def test_neighboring_regions_remain_available_as_distinct_parts(self):
        z=np.full((100,160),2.,np.float32)
        bgr=np.full((*z.shape,3),100,np.uint8)
        bgr[24:68,36:68]=[200,20,10]
        bgr[24:68,68:100]=[10,200,30]
        z[24:68,36:100]=1.
        labels=np.zeros_like(z,np.int16)
        labels[24:68,36:68]=1;labels[24:68,68:100]=2
        m,s,methods=predict(bgr,z)
        self.assertEqual(m.shape[1:],z[::STRIDE,::STRIDE].shape)
        self.assertTrue(0<len(m)==len(s)==len(methods)<=MAX_MASKS)
        self.assertEqual(mask_matches(m,labels[::STRIDE,::STRIDE],2)[3],{1,2})
        np.testing.assert_array_equal(predict(bgr,z)[0],m)

    def test_no_fake_support_for_invalid_depth(self):
        z=np.full((48,96),np.nan,np.float32)
        m,*_=predict(np.zeros((*z.shape,3),np.uint8),z)
        self.assertEqual(m.shape,(0,12,24))

    def test_no_diagonal_merges(self):
        valid=np.eye(3,dtype=bool)
        part=_components(valid,np.ones((3,2),bool),np.ones((2,3),bool))
        self.assertEqual(len(np.unique(part[valid])),3)

    def test_oracle_one_to_one_and_majority_are_not_interchangeable(self):
        labels=np.ones((20,24),int);labels[:,12:]=2
        m=labels==1;half=np.zeros_like(m);half[2:7,15:19]=True
        visible,_,clean,whole,classes=mask_matches(np.array([m,m,half]),labels,2)
        self.assertEqual(visible,{1,2}); self.assertEqual(clean,{1,2})
        self.assertEqual(whole,{1});self.assertEqual(classes['object'],3)

    def test_optical_projection_to_source_grid_does_not_clip_off_image(self):
        p=np.array([[0.,0.,1.],[12.,4.,1.],[4.,0.,0.],[-10.,0.,1.]])
        np.testing.assert_array_equal(project(p,np.eye(3),(8,8)),[[0,0],[3,1]])

    def test_cache_full_refuses_additions_but_same_size_rebuild_is_allowed(self):
        check_budget(RUN_BYTES,CACHE_BYTES,1024,1024)
        for before,cap in [(RUN_BYTES,0),(0,CACHE_BYTES)]:
            with self.assertRaises(RuntimeError):check_budget(before,cap,0,1)

    def test_appearance_routing_preserves_geometry_and_unknowns(self):
        witness=lambda key:{'witnesses':[{'frame_id':key,'obs_id':'0'}]}
        pred={'stats':{},'run_id':'run','predictions':[
            {'id':'a','score':.9,'state':'confirmed','members':[witness('1'),witness('2')]},
            {'id':'b','score':.8,'state':'confirmed','members':[witness('2'),witness('3')]}]}
        self.assertEqual(requests(pred,'run',2),{'1':[0],'2':[0],'3':[]})
        result=route(pred,lambda k: [np.nan if k=='3' else -.09])
        a,b=result['predictions']
        self.assertEqual(a['state'],'provisional')
        self.assertEqual(a['geometry_state'],'confirmed')
        self.assertEqual(b['state'],'confirmed')
        self.assertIsNone(b['clip_routing']['mean_margin'])
        self.assertEqual(pred['predictions'][0]['state'],'confirmed')

    def test_enclosure_requires_both_rovers_and_a_tight_parent(self):
        rr=('rover_a','rover_b')
        points=np.array([[i*.002,0.,1.] for i in range(30)],np.float32)
        cloud={r:points for r in rr}
        other={r:points+np.array([.025,0,0],np.float32) for r in rr}
        sizes=np.array([60,85,1000])
        views={r:{fid:(sizes,) for fid in ('f','g')} for r in rr}
        left={r:{fid:(np.array([0,2]),40.) for fid in ('f','g')} for r in rr}
        right={r:dict(frames) for r,frames in left.items()}
        self.assertIsNotNone(enclosure_candidate(cloud,other,left,right,views))
        # One rover only agrees once: no two-sided, two-capture proof.
        right['rover_b']['g']=(np.array([1,2]),40.)
        self.assertIsNone(enclosure_candidate(cloud,other,left,right,views))
        # Seeing both objects in the same broad surface must never count.
        broad={r:{fid:(np.array([2]),40.) for fid in ('f','g')} for r in rr}
        self.assertIsNone(enclosure_candidate(cloud,other,broad,broad,views))

    def test_parents_preserve_raw_links_and_cannot_chain_neighbors(self):
        def row(i):
            return {'id':str(i),'state':'confirmed','score':1.-.1*i,
                    'members':[{'robot_id':r,'witnesses':[{'frame_id':r,'obs_id':str(i)}]}
                               for r in ('rover_a','rover_b')]}
        rows=[row(i) for i in range(3)]
        proof={'rover_a':[('a1',2),('a2',3)],'rover_b':[('b1',5),('b2',6)]}
        pred={'stats':{},'predictions':rows}
        result=make_parents(pred,rows,{(0,1):proof,(1,2):proof})
        self.assertEqual(result['stats']['enclosure_parents'],[['0','1']])
        parent,single=result['predictions']
        self.assertEqual(parent['parts'],rows[:2]);self.assertEqual(single,rows[2])
        self.assertEqual(parent['enclosures'][0]['support'],proof)
        self.assertEqual(len(parent['members'][0]['witnesses']),2)
        self.assertNotIn('parts',pred['predictions'][0])
        self.assertEqual(make_parents(pred,rows,{})['predictions'],rows)


if __name__=='__main__':unittest.main()

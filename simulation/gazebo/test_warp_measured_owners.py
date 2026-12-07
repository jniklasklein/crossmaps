import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from warp_measured_owners import MeasuredOwnerWarp, apply_frame_warp
from warp_local_metrics import local_score


def frame(i,owner,*,session='a',robot='r',cal='c',z=1.,dino=(1.,0.)):
    y,x=np.mgrid[4:12,4:12];p=np.stack((x,y,np.ones_like(x)),axis=-1).reshape(-1,3)*z
    return dict(id=str(i),robot_id=robot,session_id=session,calibration_id=cal,stamp_ns=i*10**9,
                depth=np.full((16,16),z,np.float32),K=np.eye(3),T_local_camera=np.eye(4),
                surfaces=[dict(local_id='18',entity_id=owner,points_camera=p,dino=dino,quality=.9)])


class MeasuredOwnerTests(unittest.TestCase):
    def test_only_original_seeds_no_identity_cascade(self):
        source=[frame(1,'42'),frame(2,None),frame(3,None),frame(4,'11')]
        warped,stats=apply_frame_warp(source,step=1)
        self.assertEqual([f['surfaces'][0]['entity_id'] for f in warped],['42','42',None,'11'])
        self.assertIsNone(source[1]['surfaces'][0]['entity_id'])
        self.assertIs(warped[1]['surfaces'][0]['points_camera'],source[1]['surfaces'][0]['points_camera'])
        self.assertEqual(stats['recovered'],1)

    def test_no_repair_across_boundary(self):
        for last in [frame(2,None,z=1.5),frame(2,None,cal='other'),frame(2,None,session='other'),
                     frame(2,None,robot='b'),frame(2,None,dino=(0.,1.)),frame(20,None)]:
            with self.subTest(last=last['id']):
                out,_=apply_frame_warp([frame(1,'42'),last],step=1)
                self.assertIsNone(out[-1]['surfaces'][0]['entity_id'])

    def test_competing_owners_and_out_of_order(self):
        src=frame(1,'42');src['surfaces'].append(dict(src['surfaces'][0],entity_id='41',local_id='19'))
        w=MeasuredOwnerWarp(step=1);w.observe(src)
        self.assertIsNone(w.observe(frame(2,None))[0]['surfaces'][0]['entity_id'])
        with self.assertRaises(ValueError):w.observe(frame(2,None))

    def test_stability_denominator_includes_missing_views(self):
        fs=[frame(1,'42'),frame(2,None),frame(3,'11'),frame(4,'12'),frame(5,'12')]
        cohort=dict(rows=[dict(frame=f['id'],raw_sid='18',truth='pot',kind='object') for f in fs],
                    visibility={'r':{f['id']:{'pot'} for f in fs}})
        result=local_score(cohort,fs)['all']
        self.assertEqual((result['common_id'],result['no_common_id'],result['missing_one_or_both'],
                          result['adjacent_visible_opportunities']),(1,1,2,4))

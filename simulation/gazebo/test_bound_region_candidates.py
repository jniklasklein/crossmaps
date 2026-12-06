import unittest
import numpy as np

from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from bound_region_candidates import source_regions,region_certificates


def observation(fid='a1',robot='a',owner='42'):
    h,w=80,120
    z=np.full((h,w),2.,np.float32);img=np.full((h,w,3),100,np.uint8)
    z[16:56,32:76]=1.;img[16:56,32:76]=[11,85,215]
    y,x=np.mgrid[20:56:4,36:76:4]
    p=np.stack(((x-60)/100,(y-40)/100,np.ones_like(x)),axis=-1).reshape(-1,3)
    s=dict(local_id='s',entity_id=owner,points_camera=p,quality=1.)
    return dict(id=fid,robot_id=robot,session_id=robot+'session',feature_space_id='dino',rgb=img,
                depth=z,K=np.array([[100.,0,60],[0,100.,40],[0,0,1.]]),surfaces=[s])


class SourceBindingTests(unittest.TestCase):
    def test_owned_depth_connected_foreground_with_real_local_id(self):
        f=observation(); rows=source_regions(f)
        self.assertTrue(rows)
        self.assertEqual({r['eid'] for r in rows},{'42'})
        self.assertTrue(all(r['boundary']>.5 for r in rows))
        self.assertTrue(all(np.max(np.abs(r['xyz'][:,2]-1))<.001 for r in rows))
        self.assertFalse(source_regions(observation(owner=None)))

    def test_ambiguous_occluded_or_mixed_owner_not_globalized(self):
        f=observation()
        f['surfaces'].append(dict(f['surfaces'][0],local_id='other',entity_id='43'))
        self.assertFalse(source_regions(f))
        f=observation()
        f['surfaces'][0]['points_camera']=2*f['surfaces'][0]['points_camera']
        self.assertFalse(source_regions(f))

    def test_independent_actual_pairs_and_competing_parents(self):
        fs={n:observation(n,n[0],eid) for n,eid in [('a1','7'),('a2','7'),('b1','88'),('b2','88')]}
        poses={fid:np.eye(4) for fid in fs};rows=[r for f in fs.values() for r in source_regions(f)]
        c=region_certificates(rows,poses,fs,lambda a,b:a['id']!=b['id'])
        self.assertEqual(len(c),1);self.assertEqual({c[0]['left'][-1],c[0]['right'][-1]},{'7','88'})
        self.assertFalse(region_certificates(rows,poses,fs,lambda a,b:False))
        self.assertFalse(region_certificates(rows+[dict(r,eid='neighbor') for r in rows if r['robot']=='b'],
                                             poses,fs,lambda a,b:a['id']!=b['id']))

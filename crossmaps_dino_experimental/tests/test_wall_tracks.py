import sys
from pathlib import Path
from types import SimpleNamespace
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from collab_wall_tracks import SourceWallTracks,_face,_local_overlap,_registered_sessions,wall_certificates,_exposed_top,recorded_wall_overlays,_claimed_patch
from collab_shared_projection import _freeze,add_mask_tracks,_label_styles


class WallTracks(unittest.TestCase):
    def test_measured_architecture_not_short_furniture_and_no_unseen_pixels(self):
        p=np.eye(4);p[:3,:3]=[[0,0,1],[-1,0,0],[0,-1,0]];p[2,3]=.24
        k=np.array([[105.,0,90],[0,105.,60],[0,0,1]])
        d=np.full((120,180),3.2,np.float32)
        d[45:75,80:100]=1.2
        source=SourceWallTracks()
        def read(depth,stamp,name='base_footprint'):
            return source.observe(depth,k,p,stamp,np.linalg.inv(p),name)
        self.assertFalse(read(d,1,'camera')[0])
        rows,masks=read(d,2)
        self.assertEqual(len(rows),1);self.assertFalse(masks[0][1][50:70,85:95].any())
        self.assertEqual(read(d,3)[0][0]['entity_id'],rows[0]['entity_id'])
        self.assertFalse(read(d,2)[0])
        # Tall in pixels but physically low and narrow, even with same surface material.
        self.assertFalse(read(np.full_like(d,.70),4)[0])
        archived=dict(stamp_ns=2,surfaces=rows,T_local_camera=p,T_camera_base=np.linalg.inv(p),depth=d,K=k,
                      pose_quality={'capture_chain':{'base_frame':'base_footprint'}})
        overlays=recorded_wall_overlays(archived)
        self.assertEqual(len(overlays),1);self.assertTrue(np.array_equal(overlays[0][1],masks[0][1]))
        self.assertFalse(recorded_wall_overlays(dict(archived,surfaces=[])))
        self.assertFalse(recorded_wall_overlays(dict(archived,surfaces=[*rows,dict(rows[0],entity_id='wall:99')])))

    def test_freestanding_tall_flat_furnishing_reveals_background_above_it(self):
        mask=np.zeros((36,80),bool);mask[10:30,10:70]=True
        depth=np.where(mask,2.,5.)
        self.assertTrue(_exposed_top(mask,depth))
        self.assertFalse(_exposed_top(mask,np.full_like(depth,2.)))
        mask[:10,10:70]=True
        self.assertFalse(_exposed_top(mask,np.where(mask,2.,5.)))

    def test_parallel_disjoint_opposite_and_edge_only_are_not_wall_continuations(self):
        yy,zz=np.meshgrid(np.arange(20)*.075,np.arange(16)*.08)
        p=np.stack((np.full_like(yy,2),yy,zz),axis=-1).reshape(-1,3)
        origin=np.zeros(3);a=_face(p,origin)
        self.assertTrue(_local_overlap(a,_face(p+[0,.17,0],origin)))
        for displacement,eye in (([.09,0,0],origin),([0,1.36,0],origin),([0,1.9,0],origin),([0,0,0],[4,0,0])):
            self.assertFalse(_local_overlap(a,_face(p+displacement,np.asarray(eye))))

    def test_flat_wall_cannot_self_register_or_justify_a_shift(self):
        K={};S={};C={}
        backend=SimpleNamespace(robots={'A':'a','B':'b'},keyframes=K,submaps=S,constraints=C,
                                _distinct_views=lambda a,b:a['id']!=b['id'])
        for robot,source in backend.robots.items():
            sm=dict(aligned=True,T_world_submap=np.eye(4));S[robot]=sm
            for i in (1,2):
                fid=robot+str(i);K[fid]=dict(id=fid,source_id=source,robot_id=robot,submap_id=robot,
                    stamp_ns=i,T_submap_camera=np.eye(4))
        self.assertEqual(_registered_sessions(backend),set())
        for i in (1,2):C[i]=dict(kind='loop',active=True,state='accepted',corroborations=2,source_frame='A'+str(i),
                    target_frame='B'+str(i),T_targetcamera_sourcecamera=np.eye(4))
        self.assertEqual(_registered_sessions(backend),{('a','b')})
        S['B']['T_world_submap'][0,3]=.40
        self.assertEqual(_registered_sessions(backend),set())
        self.assertEqual(wall_certificates(backend,{}),[])

    def test_existing_native_owner_suppresses_only_same_measured_face(self):
        yy,zz=np.meshgrid(np.arange(18)*.08,np.arange(15)*.08)
        p=np.stack([np.ones_like(yy)*2,yy,zz],axis=-1).reshape(-1,3)
        face=_face(p,np.zeros(3))
        def obs(points):return dict(face,pose=np.eye(4),frame={'surfaces':[dict(entity_id='e',points_camera=points)]})
        self.assertTrue(_claimed_patch([obs(p),obs(p)],'e'))
        self.assertFalse(_claimed_patch([obs(p),obs(p+[.1,0,0])],'e'))
        self.assertFalse(_claimed_patch([obs(p),obs(p[:13])],'e'))

    def test_confirmed_furnishing_not_repainted_by_wall(self):
        image=np.zeros((4,6,3),np.uint8);pixels=np.zeros((4,6),np.int32);pixels[:2,:2]=1
        frame=_freeze('A','s',1,1.,image,pixels,('7',))
        object_mask=np.zeros((4,6),bool);object_mask[2:,:2]=True
        frame=add_mask_tracks(frame,[('wall:1',np.ones((4,6),bool)),('mask:part:3',object_mask)],(4,6))
        wall='a'*20;object1='b'*20;object2='c'*20
        _,classes,_,styles=_label_styles(frame,{'7':object1,'mask:part:3':object2,'wall:1':wall})
        shown=np.array([s[2] if s else None for s in styles])[classes]
        self.assertTrue((shown[:2,:2]==object1).all());self.assertTrue((shown[2:,:2]==object2).all())
        self.assertTrue((shown[:,2:]==wall).all())

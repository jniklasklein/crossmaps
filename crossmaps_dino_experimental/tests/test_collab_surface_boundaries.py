import unittest
from types import SimpleNamespace

import numpy as np
from collab_surface_boundaries import refine_surface_support, suppress_boundary_projection, CaptureBoundaryGuard
from collab_shared_projection import _freeze


def scene(planar=False):
    size=(140,200)
    b=np.full((*size,3),106,np.uint8);z=np.full(size,3.,np.float32)
    z[50:110,30:125]=1.6;b[50:110,30:125]=(38,53,71)
    z[26:50,57:88]=1.6 if planar else 1.82
    b[26:50,57:88]=(45,76,145)
    k=np.array([[190.,0,100.],[0.,190.,70.],[0.,0.,1.]])
    xx,yy=[],[]
    for y in range(52,109,5):
        for x in range(32,124,6):xx.append(x);yy.append(y)
    n=len(xx)
    for y in range(28,50,4):
        for x in range(59,87,4):xx.append(x);yy.append(y)
    xx,yy=np.array(xx),np.array(yy);d=z[yy,xx]
    pts=np.stack(((xx-100)*d/190,(yy-70)*d/190,d),axis=1).astype('f')
    return b,z,k,xx,yy,pts,n


class Boundaries(unittest.TestCase):
    def test_secondary_measured_silhouette_not_owned_by_planar_sister(self):
        b,z,k,x,y,p,n=scene();raw=p.copy()
        s=dict(local_id='1',entity_id='9',points_camera=p)
        mask=dict(s,entity_id='mask:2')
        out,veto=refine_surface_support(b,z,k,[s,mask])
        np.testing.assert_array_equal(out[0]['points_camera'],p[:n])
        np.testing.assert_array_equal(s['points_camera'],raw);self.assertIs(out[1],mask)
        self.assertEqual(out[0]['entity_id'],'9')
        self.assertTrue(veto)
        owners=np.full(z.shape,9,np.int32);owners[32,68]=11
        frame=_freeze('r','s',10,20.,b,owners)
        after=suppress_boundary_projection(frame,veto)
        self.assertEqual(after.owners[32,68],11)
        self.assertEqual(after.owners[34,70],-1)
        self.assertEqual(after.owners[62,40],9)
        self.assertEqual(frame.owners[34,70],9)

    def test_color_boundary_alone_or_missing_dominant_face_abstains(self):
        b,z,k,x,y,p,n=scene(planar=True)
        s=dict(local_id='1',entity_id='9',points_camera=p)
        out,veto=refine_surface_support(b,z,k,[s])
        self.assertIsNone(veto);self.assertIs(out[0],s)
        b,z,k,x,y,p,n=scene()
        s=dict(s,points_camera=p[-4:])
        out,veto=refine_surface_support(b,z,k,[s])
        self.assertIsNone(veto);self.assertIs(out[0],s)

    def test_veto_scoped_to_this_owner_and_current_depth_before_fusion(self):
        b,z,k,x,y,p,n=scene()
        node=SimpleNamespace(_effective_entity_id=lambda v:v,entity_memory=SimpleNamespace(segment_entity={1:9}))
        ii=np.arange(len(p));g=CaptureBoundaryGuard(b,z,k,p,x,y)
        g.prepare({1:{'point_chunks':[ii]}})
        self.assertIsNone(g.excluded(2,ii))
        keep=~g.excluded(1,ii)
        self.assertTrue(all(keep[:n]));self.assertFalse(any(keep[n:]))
        self.assertEqual(set(g.projection_veto(node)[2]),{'9'})

    def test_invalid_camera_and_supplemental_floor_are_not_native_owners(self):
        b,z,k,x,y,p,n=scene()
        surface=dict(local_id='2',entity_id='floor:1',points_camera=p)
        rows,veto=refine_surface_support(b,z,k,[surface])
        self.assertIs(rows[0],surface);self.assertIsNone(veto)
        surface=dict(surface,entity_id='3')
        k[0,0]=np.nan
        rows,veto=refine_surface_support(b,z,k,[surface])
        self.assertIs(rows[0],surface);self.assertIsNone(veto)

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np

from collab_backend import Backend
from collab_part_appearance import (CAPTURE_DINO_VERSION, MAX_CAPTURE_DINO_DIM, MAX_CAPTURE_DINO_SURFACES,
                                    capture_dino, descriptor, attach_capture_dino, retained_support)
from test_collab_identity_inspector import observation


def grid():
    return dict(features=np.eye(16,dtype=np.float32).reshape(4,4,16),
                meta=dict(orig_w=4,orig_h=2,scale_x=2.,scale_y=2.,offset_x=0.,offset_y=2.,patch_size=2))


class CaptureAppearanceTests(unittest.TestCase):
    def test_letterbox_unique_cells_with_projection_and_no_offscreen_clamping(self):
        p=np.array([[.1,.1,1],[.2,.1,1],[1.5,.2,1],[-1,0,1],[3,0,-1],[4.,.2,1],[np.nan,1,1]],np.float32)
        got=capture_dino(grid(),p,np.eye(3))
        want=np.zeros(16);want[[4,5]]=2**-.5
        np.testing.assert_allclose(got,want,atol=1e-7)
        self.assertIsNone(capture_dino(grid(),p[3:],np.eye(3)))
        self.assertIsNone(capture_dino({},p,np.eye(3)))
        bad=grid();bad['meta']['offset_x']=800
        self.assertIsNone(capture_dino(bad,p,np.eye(3)))

    def test_pools_only_points_that_keyframe_will_actually_retain(self):
        rng=np.random.RandomState(7)
        points=np.c_[rng.uniform(.01,3.99,512),rng.uniform(.01,1.99,512),np.ones(512)].astype('f')
        s={'local_id':'5','entity_id':None,'quality':.7,'points_camera':points}
        with patch('collab_part_appearance.capture_dino',wraps=capture_dino) as pool:
            attach_capture_dino([s],grid(),np.eye(3))
        np.testing.assert_array_equal(pool.call_args.args[1],retained_support(points))
        self.assertEqual(len(pool.call_args.args[1]),180)
        self.assertIsNone(s['entity_id'])
        self.assertEqual(s['capture_dino'].shape,(16,))

    def test_limits_and_invalid_grid_or_descriptor_degrade_to_missing(self):
        points=np.eye(3,dtype='f')+np.array([.1,.1,1.])
        tracks=[dict(local_id=str(i),quality=.9,points_camera=points) for i in range(MAX_CAPTURE_DINO_SURFACES+5)]
        tracks[-1]['quality']=.2
        attach_capture_dino(tracks,grid(),np.eye(3))
        self.assertEqual(sum('capture_dino' in s for s in tracks),MAX_CAPTURE_DINO_SURFACES)
        self.assertNotIn('capture_dino',tracks[-1])
        for bad in [np.ones(MAX_CAPTURE_DINO_DIM+1), [np.nan], np.zeros(384), np.ones((3,2))]:
            self.assertIsNone(descriptor(bad))

    def test_bounded_optional_half_precision_archive_legacy_and_replay(self):
        for version,has in [(None,False),('unsupported',False),(CAPTURE_DINO_VERSION,True)]:
            with self.subTest(version=version),tempfile.TemporaryDirectory() as tmp:
                folder=Path(tmp); b=Backend({'verifications_per_keyframe':0},folder)
                f=observation('A'); d=np.array([.1,.3,-.9],np.float32)
                if version:f['capture_dino_version']=version
                f['surfaces'][0]['capture_dino']=d
                f['surfaces'][1]['capture_dino']=np.ones(MAX_CAPTURE_DINO_DIM+1)
                b.ingest(f)
                with np.load(next(folder.glob('frame-*.npz')),allow_pickle=False) as z:
                    self.assertEqual('s0_capture_dino' in z.files,has)
                    self.assertNotIn('s1_capture_dino',z.files)
                    if has:self.assertEqual(z['s0_capture_dino'].dtype,np.dtype('float16'))
                stored=next(iter(Backend.replay(folder).keyframes.values()))
                self.assertEqual(stored.get('capture_dino_version'),CAPTURE_DINO_VERSION if has else None)
                self.assertEqual('capture_dino' in stored['surfaces'][0],has)
                if has:
                    np.testing.assert_allclose(stored['surfaces'][0]['capture_dino'],descriptor(d),atol=.0004)
                    self.assertEqual(stored['surfaces'][0]['capture_dino'].dtype,np.float32)
                np.testing.assert_array_equal(stored['surfaces'][0]['dino'],[1,0])

    def test_backend_also_caps_external_descriptor_rows(self):
        b=Backend({}); f=observation('A')
        f['capture_dino_version']=CAPTURE_DINO_VERSION
        f['surfaces']=[dict(f['surfaces'][0],local_id=str(i),capture_dino=np.array([0.,1.],np.float32))
                       for i in range(MAX_CAPTURE_DINO_SURFACES+4)]
        saved=b._validated(f)['surfaces']
        self.assertEqual(len(saved),len(f['surfaces']))
        self.assertEqual(sum('capture_dino' in s for s in saved),MAX_CAPTURE_DINO_SURFACES)

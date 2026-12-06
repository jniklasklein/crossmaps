import tempfile
import unittest

import numpy as np

from collab_backend import Backend
from collab_occluded_parts import SourceOcclusionParents


class OcclusionTests(unittest.TestCase):
    @staticmethod
    def _frame(seq,z=1.87,source='A:s',extra=False):
        depth=np.full((112,144),2.,np.float32);depth[40:60]=z
        K=np.array([[700.,0,70.],[0,700.,48.],[0.,0.,1.]])
        parts=[]
        for k,(x0,y0) in enumerate([(10,7),(10,15)]+([(11,7)] if extra else [])):
            y,x=np.mgrid[y0:y0+3,x0:x0+6];x=x.ravel()*4;y=y.ravel()*4
            p=np.stack([(x-K[0,2])*2/K[0,0],(y-K[1,2])*2/K[1,1],np.full(x.shape,2.)],axis=1)
            parts.append(dict(local_id=f'maskseg:part:{k}',entity_id=f'mask:part:{k}',quality=1.,
                points_camera=p,dino=np.array([1.,0.]),clip=None,observation_support='current_mask_depth'))
        return dict(id=str(seq),source_id=source,robot_id='A',session_id='s',seq=seq,stamp_ns=seq*10**9,
                    T_local_camera=np.eye(4),surfaces=parts,depth=depth,K=K,rgb=np.full((*depth.shape,3),120,np.uint8))

    def test_two_changed_views_then_actual_free_space_withdraws(self):
        t=SourceOcclusionParents('A:s')
        for i in (1,2):t.observe(self._frame(i),lambda a,b:False)
        self.assertFalse(t.predictions()['parents'])
        t.observe(self._frame(3),lambda a,b:a!=b)
        parent,=t.predictions()['parents'];self.assertEqual(len(parent['witnesses']),3)
        for obs in parent['witnesses']:
            self.assertTrue(all(y<40 or y>=60 for sub in obs['uv'].values() for x,y in sub))
        t.observe(self._frame(4,z=2.25),lambda a,b:a!=b)
        self.assertFalse(t.predictions()['parents']);self.assertEqual(t.summary()['free_space_vetoes'],1)

    def test_competing_part_session_capacity_and_invalid_measurements(self):
        t=SourceOcclusionParents('A:s')
        for i in (1,2):t.observe(self._frame(i,extra=True),lambda a,b:True)
        self.assertFalse(t.predictions()['parents']);self.assertEqual(t.summary()['conflicting_pairs'],2)
        with self.assertRaises(ValueError):t.observe(self._frame(3,source='A:other'),lambda *_:True)
        t=SourceOcclusionParents('A:s',capacity=1)
        for i in (1,2):t.observe(self._frame(i,extra=True),lambda a,b:True)
        self.assertEqual(len(t.records),1);self.assertGreater(t.overflow,0)
        self.assertFalse(t.predictions()['parents'])
        for value in (np.nan,0.,2.):
            t=SourceOcclusionParents('A:s')
            for i in (1,2):t.observe(self._frame(i,z=value),lambda *_:True)
            self.assertFalse(t.predictions()['parents'])

    def test_older_or_same_stamp_cannot_vote_and_missing_current_support_cannot_seed(self):
        t=SourceOcclusionParents('A:s')
        f=self._frame(1);del f['surfaces'][0]['observation_support'];t.observe(f,lambda *_:True)
        t.observe(self._frame(1),lambda *_:True)
        self.assertFalse(t.records)

    def test_shadow_backend_roundtrip_and_reset_never_change_rows(self):
        with tempfile.TemporaryDirectory() as path:
            backend=Backend(dict(occluded_parent_shadow=True,compact_part_links=True,keyframe_seconds=0.),store_dir=path)
            # Independent-view threshold deliberately remains unmet: identical images.
            frames=[self._frame(i) for i in (1,2)]
            for f in frames:
                f.update(calibration_id='cam',feature_space_id='space',global_descriptor=np.array([1.,0.]),
                         rgb_stamp_ns=f['stamp_ns'],points_camera=np.vstack([p['points_camera'] for p in f['surfaces']]))
                backend.ingest(f)
            src=backend.robots['A']
            self.assertIn(src,backend.snapshot()['stats']['occluded_parent_shadow'])
            self.assertFalse(backend.entity_links)
            again=Backend.replay(path)
            self.assertEqual(again.snapshot()['stats']['occluded_parent_shadow'],backend.snapshot()['stats']['occluded_parent_shadow'])
            self.assertTrue(all(s.get('observation_support')=='current_mask_depth' for f in again.keyframes.values() for s in f['surfaces']))
            frames[-1].update(session_id='different')
            again.ingest(frames[-1]);self.assertNotIn(src,again.snapshot()['stats']['occluded_parent_shadow'])

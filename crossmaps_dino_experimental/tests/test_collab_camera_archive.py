import io
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
import zlib

import numpy as np
from collab_backend import Backend
import collab_camera_archive as arc
from collab_shared_projection import _freeze,add_mask_tracks,projection_from_keyframe,render_shared_projection_with_ids
from test_collab_retention import observation
from test_collab_shared_projection import CANONICAL,live_frame


class CameraOwnershipArchive(unittest.TestCase):
    def sample(self):
        p,_,rgb=live_frame('A',7)
        # Include a competing mask, foreground/wall overlap and tentative pixels.
        owners=p.owners.copy();owners[2:6,8:21]=-8
        p=replace(p,owners=owners)
        y,x=np.indices(owners.shape)
        p=add_mask_tracks(p,[('mask:3',(x>40)&(x<80)),('mask:4',(x>62)&(x<100)),
                             ('wall:1',y<41)],owners.shape)
        f=observation();f.update(rgb=rgb,depth=np.ones_like(owners,np.float32),rgb_stamp_ns=p.stamp_ns)
        return f,p

    def test_live_masks_round_trip_after_store_restart_and_relink(self):
        f,p=self.sample()
        with tempfile.TemporaryDirectory() as temp:
            directory=Path(temp);b=Backend({},directory)
            b.ingest(dict(f,_capture_camera_ownership=p));(key,)=b.keyframes
            frame=b.keyframes[key]
            self.assertNotIn('_capture_camera_ownership',frame)
            self.assertNotIn(CANONICAL.encode(),frame[arc.FIELD])
            self.assertEqual(frame[arc.STATUS],arc.EXACT)
            measured=(directory/f'frame-{key}.npz').stat().st_size
            self.assertEqual(b.store_bytes,measured)
            restored=Backend({},directory);self.assertEqual(restored.store_bytes,measured)
            replay=projection_from_keyframe(restored.keyframes[key],22.)
            self.assertEqual(replay.evidence_kind,arc.EXACT)
            self.assertTrue(np.array_equal(replay.owners,p.owners));self.assertTrue(np.array_equal(replay.mask_owners,p.mask_owners))
            self.assertEqual(replay.mask_ids,p.mask_ids);self.assertFalse(replay.owners.flags.writeable)
            for membership in ({'7':CANONICAL},{'7':CANONICAL,'mask:3':CANONICAL,'wall:1':'b'*20},
                               {'mask:3':'c'*20,'mask:4':'d'*20},{}):
                self.assertEqual(render_shared_projection_with_ids(replay,membership),render_shared_projection_with_ids(p,membership))
            # Colored pixels did NOT create local entities, closures or a single graph link.
            self.assertFalse(restored.entity_links);self.assertFalse(restored.keyframes[key]['surfaces'])

    def test_bound_capture_and_corruption_fall_back_not_reinterpreted(self):
        f,p=self.sample();blob,_=arc.encode(f,p)
        for bad in (dict(session_id='someone'),dict(robot_id='B'),dict(rgb_stamp_ns=2),dict(rgb=f['rgb']^255)):
            self.assertIsNone(arc.decode(dict(f,**bad,**{arc.FIELD:blob}),0.))
        header=6+int.from_bytes(blob[4:6],'big')
        for corrupt in (blob[:-1],blob+b'trailing',b'bad'+blob,blob[:header]+zlib.compress(bytes(2_000_000)),
                        b'X'*(arc.MAX_PACKET+1)):
            self.assertIsNone(arc.decode(dict(f,**{arc.FIELD:corrupt}),0.))
        f['surfaces']=[dict(entity_id='7',points_camera=np.array([[0,0,1]]))];f['K']=np.eye(3)
        self.assertEqual(projection_from_keyframe(f,0.).evidence_kind,'sparse_recorded_support')
        self.assertFalse(arc.encode(f,replace(p,session_id='other'))[0])
        # Random ownership not compressible within the hard packet limit.
        noisy=np.random.default_rng(5).integers(1,2**30,(300,410),dtype=np.int32)
        image=np.zeros((*noisy.shape,3),np.uint8)
        p=_freeze('A','session',p.stamp_ns,0.,image,noisy)
        self.assertEqual(arc.encode(dict(f,rgb=image),p),(None,'raster_too_large'))

    def test_optional_bytes_yield_to_both_exact_quotas(self):
        f,p=self.sample()
        with tempfile.TemporaryDirectory() as ctrl:
            b=Backend({},Path(ctrl));b.ingest(f);size=b.store_bytes
        for external in (False,True):
            requests=[]
            def budget(n):requests.append(n);return n<=size,'tight quota'
            with tempfile.TemporaryDirectory() as temp:
                b=Backend({} if external else dict(max_store_bytes=size),Path(temp),
                          evidence_budget=budget if external else None)
                b.ingest(dict(f,_capture_camera_ownership=p));self.assertEqual(b.store_bytes,size)
                self.assertEqual(len(b.keyframes),1);self.assertNotIn(arc.FIELD,next(iter(b.keyframes.values())))
                if external:self.assertEqual(len(requests),2);self.assertGreater(requests[0],requests[1])

    def test_restore_refuses_malformed_npz_entries_and_packets_from_transport(self):
        for value in (np.array([42],np.uint32),np.zeros((2,3),np.uint8),np.zeros(arc.MAX_PACKET+1,np.uint8)):
            data=io.BytesIO();np.savez_compressed(data,**{arc.FIELD:value});data.seek(0)
            with np.load(data,allow_pickle=False) as z:
                frame={};arc.load_archive(frame,z);self.assertNotIn(arc.FIELD,frame)
        f,p=self.sample();blob,_=arc.encode(f,p)
        with tempfile.TemporaryDirectory() as temp:
            b=Backend({},Path(temp));b.ingest(dict(f,**{arc.FIELD:blob}))
            self.assertNotIn(arc.FIELD,next(iter(b.keyframes.values())))

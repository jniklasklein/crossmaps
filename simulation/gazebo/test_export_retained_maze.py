import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from export_retained_maze import digest, export, gaps, join_cutoff, label


class WholeRouteExportTests(unittest.TestCase):
    def test_strict_holdout_cutoff(self):
        key='a'*20
        cut={'kind':'terminal_estimator_geometry','run_id':'r','frames':{key:[]}}
        frozen={'run_id':'r','estimator_cutoff_sha256':'abc','frames':{key:{}},'retained':1,'associated':1}
        self.assertEqual(list(join_cutoff('r',cut,frozen,'abc')), [key])
        for bad in (dict(frozen, associated=0),dict(frozen, frames={'b'*20:{}}),
                    dict(frozen, estimator_cutoff_sha256='different'),dict(frozen, run_id='other')):
            with self.assertRaises(ValueError):
                join_cutoff('r',cut,bad,'abc')
        with self.assertRaises(ValueError):
            gaps([{'stamp_ns':1},{'stamp_ns':1}])

    def test_exact_capture_copy_and_separate_oracle(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            run='20261130-133838-55392'
            trial=root/run
            src=root/'src'
            out=root/'fixture'
            (trial/'world').mkdir(parents=True)
            src.mkdir()
            scene=trial/'world'/'crossmaps_lab.sdf'
            scene.write_text('<sdf><world><model name="maze_architecture"><static>true</static><link name="room">'
                             '<visual name="east"><pose>0 0 2.5 0 0 0</pose><geometry><box><size>6 6 1</size>'
                             '</box></geometry></visual></link></model></world></sdf>')
            def save(name, value):
                (trial/name).write_text(json.dumps(value))
            save('experiment.json',{'run_id':run,'scenario':'rendezvous_maze_v1','route_variant':'test','local_pose':'scan'})
            save('route.json',{'run_id':run,'scenario_id':'rendezvous_maze_v1','status':'completed',
                               'windows':[{'id':'one','kind':'hold','start_ns':2,'end_ns':3,'completed':True}]})
            save('coordinator-config.json',{})
            K=np.array([[4.,0,4],[0,4.,4],[0,0,1.]])
            depth=np.full((8,8),2,np.float32)
            bgr=np.zeros((8,8,3),np.uint8)
            bgr[:,:,0]=50
            T=np.eye(4)
            T[1,3]=3.5   # Deliberately different from the evaluator world pose.
            cut,poses={},{}
            for idx,(r,t) in enumerate([('rover_a',1),('rover_b',3),('rover_a',10_000_000_001)]):
                key=f'{idx:020x}'
                meta=dict(robot_id=r, stamp_ns=t, id=key, source_id=r, submap_id=r, session_id=r,seq=idx)
                np.savez(src/f'frame-{key}.npz', metadata=json.dumps(meta),rgb=bgr, depth=depth,K=K,
                         T_local_camera=T,T_camera_base=np.eye(4),camera_ownership=np.array([[777]]))
                cut[key]=[r,r,t,[]]
                poses[key]={'robot':r,'stamp_ns':t,'T_world_camera':np.eye(4).tolist()}
            (src/('frame-'+'c'*20+'.npz')).write_bytes(b'later parked frame, must not even be opened')
            save('probe-estimator-cutoff.json',dict(run_id=run,kind='terminal_estimator_geometry',frames=cut))
            save('probe-keyframe-truth.json',dict(run_id=run,estimator_cutoff_sha256=digest(trial/'probe-estimator-cutoff.json'),
                                                 frames=poses,retained=3,associated=3))
            manifest=export(trial,src,out,sensors_only=True)
            self.assertEqual(manifest['source_gaps']['rover_a']['min_s'],10)
            self.assertFalse((out/'evaluation').exists())
            expected={'bgr','depth','K','T_local_camera','stamp_ns'}
            with np.load(out/'rover_a'/'1.npz',allow_pickle=False) as d:
                self.assertEqual(set(d.files),expected)
                np.testing.assert_array_equal(d['bgr'],bgr)
                np.testing.assert_array_equal(d['T_local_camera'],T)
            label(out,trial/'probe-keyframe-truth.json')
            with np.load(out/'evaluation'/'rover_a'/'1.npz',allow_pickle=False) as d:
                self.assertEqual(set(d.files),{'labels','T_world_camera'})
                np.testing.assert_array_equal(d['T_world_camera'],np.eye(4))
                self.assertTrue((d['labels']>0).all())
            self.assertEqual(len(json.loads((out/'evaluation'/'receipt.json').read_text())['rasters']),3)
            another=root/'second'
            export(trial,src,another)
            self.assertEqual(digest(out/'manifest.json'),digest(another/'manifest.json'))
            self.assertEqual(digest(out/'evaluation'/'receipt.json'),digest(another/'evaluation'/'receipt.json'))
            with self.assertRaises(FileExistsError):
                export(trial,src,out)


if __name__=='__main__':
    unittest.main()

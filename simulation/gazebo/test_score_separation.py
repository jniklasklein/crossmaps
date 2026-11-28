import json
from pathlib import Path
import tempfile
import unittest

from probes.score_separation import descriptors, evaluate, np
from collab_backend import Backend
from collab_separation import auc, bounded_indices, score_separation


class SeparationTests(unittest.TestCase):
    def test_auc_direction_ties_empty_and_bounded_sampling(self):
        self.assertEqual(auc([2.,2.],[1.,0.]),1.)
        self.assertEqual(auc([1.,2.],[2.,3.]),.125)
        self.assertEqual(auc([1.,1.],[1.]),.5)
        self.assertIsNone(auc([],[1.]))
        self.assertEqual(list(bounded_indices(0,2)),[])
        self.assertEqual(list(bounded_indices(3,8)),[0,1,2])
        self.assertEqual(list(bounded_indices(10,3)),[1,5,8])

    def fixture(self,run,missing_geometry=False):
        folder=run/'evidence'
        folder.mkdir()
        backend=Backend()
        sessions={}
        self.frames=[]
        for i,r in enumerate(('rover_a','rover_b')):
            session=sessions[r]=dict(session_id=r+'-session',keyframe_ids=[])
            for j,t in enumerate((2,3,12,13,22)):
                key=f'{i*5+j:020x}'
                session['keyframe_ids'].append(key)
                vec=np.array([1., 0.] if i==0 or t>=10 else [0.,1.],np.float32)
                surfaces=[dict(local_id=str(s),entity_id=None,points_camera=np.zeros((0,3),np.float32),
                           quality=s/36.,clip=vec if s%2==0 else None,
                           dino=vec if s%2 else None) for s in range(36)]
                frame=dict(id=key,source_id=r,robot_id=r,session_id=session['session_id'],
                           stamp_ns=t,feature_space_id='fixture',surfaces=surfaces,global_descriptor=vec,
                           geometry_descriptor=None if missing_geometry and i==1 and t==2 else vec,
                           rgb=np.zeros((100,160,3),np.uint8),depth=np.ones((100,160),np.float32),
                           K=np.eye(3),T_local_camera=np.eye(4),points_camera=np.zeros((0,3)),colors=np.zeros((0,3)))
                (folder/f'frame-{key}.npz').write_bytes(Backend._encode_frame(frame))
                # The offline loader reproduces the online feature selection
                # and normalization. No intermediate JPEG/depth processing.
                backend._cache_features(frame)
                self.frames.append(frame)
                restored=descriptors(folder,frame)
                for name in ('dino','clip'):
                    np.testing.assert_array_equal(frame['_surface_features'][name],restored['_surface_features'][name])
        state={'schema':'crossmaps_collaborative_store_v1','sessions':sessions,'robots':{r:r for r in sessions}}
        (folder/'state.json').write_text(json.dumps(state))
        w=lambda name,kind,start,end: dict(id=name,kind=kind,start_ns=start,end_ns=end,status='closed')
        b=dict(schema=1,run_id='trial',scenario_id='twin_rooms_v1',status='completed',
               appearance='distinct',protocol_clean=True,complete_telemetry=True,experiment={'retrieval_mode':'geometry'},
               windows=[w('a','alias_negative',1,5),w('b','rendezvous',10,15),w('c','transit',20,25)])
        (folder/'evaluation.json').write_text(json.dumps({'schema':1,'run_id':'trial','status':'ready','benchmark':b}))
        return folder

    def test_same_population_for_both_arms_and_no_transit(self):
        with tempfile.TemporaryDirectory() as root:
            self.fixture(Path(root),missing_geometry=True)
            result=evaluate(Path(root))
            for r in result['scores'].values():
                self.assertEqual((r['aliases']['n'],r['shared_views']['n'],r['auc']),(2,4,1.0))
            a,p=result['windows']
            self.assertEqual(result['frames_outside_scored_holds'],2)
            self.assertEqual(a['possible_pairs'],4)
            self.assertEqual(a['unknown_pairs'],{'unscorable_in_at_least_one_arm':2})
            self.assertEqual(p['scored_common'],4)
            r=evaluate(Path(root),1)
            self.assertTrue(all(w['capped_out']==3 for w in r['windows']))
            self.assertEqual(r,evaluate(Path(root),1))
            windows=json.loads((Path(root)/'evidence/evaluation.json').read_text())['benchmark']['windows']
            direct=score_separation(self.frames,windows,limit=1)
            for k in ('scores','windows','warnings','frames_outside_scored_holds'):
                self.assertEqual(direct[k],r[k])

    def test_missing_metadata_reported_and_running_trial_refused(self):
        with tempfile.TemporaryDirectory() as root:
            folder=self.fixture(Path(root))
            (folder/'frame-00000000000000000000.npz').unlink()
            self.assertEqual(evaluate(Path(root))['unreadable_frame_metadata'],1)
            path=folder/'evaluation.json'
            report=json.loads(path.read_text())
            report['benchmark']['status']='dwelling'
            path.write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError,'completed'):
                evaluate(Path(root))


if __name__=='__main__':
    unittest.main()

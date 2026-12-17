"""Fixture-free causal controls for the five arms."""
from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

import collab_scene_pipeline as pipe
from scene_replay27 import describe, dump, replay, schedule
from scene_score27 import joint, trajectory, read_predictions


def frame(owner, key, time, x=0.):
    camera = np.eye(4)
    camera[0,3] = x
    # Colour-dependent information survives the staged roundtrip.
    rgb = np.random.default_rng(42).integers(0,256,(48,64,3),dtype=np.uint8)
    points = np.column_stack((np.linspace(-.2,.2,16),np.zeros(16),np.ones(16)))
    return dict(id=key,source_id=owner,robot_id=owner,arrival_s=time,
                rgb=rgb, depth=np.ones((48,64),np.float32),
                K=np.array([[30.,0,32],[0,30,24],[0,0,1]]),
                T_local_camera=camera,feature_space_id='v1',global_descriptor=[1,0],
                surfaces=[dict(entity_id='chair',local_id='first',quality=1.,
                               points_camera=points,dino=[1,0])])


class ScenePipeline(unittest.TestCase):
    def test_prefix_and_owner_local_memory(self):
        frames = [frame('a','1',0),frame('b','2',1),frame('a','3',2),frame('b','4',3)]
        self.assertEqual(describe(frames)['repeated'],2)
        for queries,_ in schedule(frames).values():
            self.assertNotIn(('1','b'),queries)
            self.assertEqual(queries['3','b'],['2'])
            self.assertEqual(queries['4','a'],['1','3'])
        frames[-1]['source_id'] = 'another session'
        with self.assertRaises(ValueError):
            schedule(frames)

    def test_empty_graph_does_not_fall_back_to_images(self):
        first,last = frame('a','1',0),frame('b','2',0)
        first['surfaces'] = []
        plans = schedule([first,last])
        self.assertEqual(plans['global'][0]['1','b'],['2'])
        self.assertEqual(plans['objects'][0]['1','b'],[])
        self.assertEqual(plans['graph'][0]['2','a'],[])

    def test_graph_penalizes_incompatible_spacing_only_in_c(self):
        query,wide,close = frame('a','q',1),frame('b','a',0),frame('b','b',0)
        for f,span in ((query,.5),(wide,1.5),(close,.5)):
            first = f['surfaces'][0]
            f['surfaces'].append(dict(first,entity_id='lamp',dino=[0,1],
                                      points_camera=first['points_camera']+[span,0,0]))
        plans = schedule([wide,close,query])
        self.assertEqual(plans['objects'][0]['q','b'],['a','b'])
        self.assertEqual(plans['graph'][0]['q','b'],['b','a'])

    def test_lossless_staged_context_and_charged_cache(self):
        q, t = frame('a','1',1),frame('b','2',0)
        t['depth'][0,0] = np.nan
        packets = pipe.pack(t)
        sizes = pipe.sizes_and_audit(t, packets)
        lane = pipe.Lane()
        def receive(kind):
            self.assertIn(('2',kind),lane.seen)
            return pipe.unpack(*packets) if kind=='context' else pipe.unpack(packets[0])
        def check(ok):
            return pipe.compare(pipe.ARMS['E'],lane,q,'2',sizes,receive,
                                lambda q,t:dict(ok=ok,T_target_source=np.eye(4)))
        self.assertIsNone(check(False))
        self.assertFalse(lane.payload['context'])
        self.assertGreater(lane.payload['geometry'],0)
        self.assertFalse(check(True)['context']['veto'])
        self.assertGreater(lane.payload['context'],0)
        charged = lane.payload.copy()
        check(True)
        self.assertEqual(charged,lane.payload)

    def test_all_arms_empty_and_no_implicit_link(self):
        frames = [frame('a','1',0),frame('b','2',1)]
        plans = schedule(frames)
        q = frames[0]
        packets = pipe.pack(q)
        inv = {'1':(tuple(map(len,packets)),pipe.unpack(packets[0]),packets)}
        runs = {k:replay(frames,v,plans[v.rank],inv,{('2','1'):None})
                for k,v in pipe.ARMS.items()}
        for run in runs.values():
            self.assertEqual(len(run['components']),2)
            self.assertFalse(run['proofs'])
        self.assertGreater(runs['D']['bytes'],runs['E']['bytes'])

    def test_no_unknown_upgrade_or_scale_fit(self):
        self.assertEqual(joint('unknown','correct'),'unknown')
        self.assertEqual(joint('unknown','wrong'),'wrong')
        gt = {str(n):frame('a',str(n),n,n)['T_local_camera'] for n in range(3)}
        other = {k:T.copy() for k,T in gt.items()}
        for T in other.values():
            T[0,3] += 7
        self.assertAlmostEqual(trajectory(other,gt)['rmse_m'],0)
        for T in other.values():
            T[0,3] *= 2
        self.assertGreater(trajectory(other,gt)['rmse_m'],.5)

    def test_modified_prediction_refused(self):
        from scene_replay27 import sources
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            dump(root/'seal.json',dict(code=sources(),hashes=dict.fromkeys(pipe.ARMS,'invalid')))
            dump(root/'A.json',{})
            with self.assertRaises(ValueError):
                read_predictions(root)


if __name__ == '__main__':
    unittest.main()

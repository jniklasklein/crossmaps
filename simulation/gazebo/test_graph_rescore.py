from pathlib import Path
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/"probes"))
from retain_probe_truth import add_snapshot, atomic_export, snapshot_for_frames
from rescore_graph import load_truth, relative_errors


def shifted(x):
    value = np.eye(4)
    value[0,3] = x
    return value


class RescoreTests(unittest.TestCase):
    def test_startup_shutdown_coverage_and_run_checks(self):
        poses={'rover_a':{},'rover_b':{}}
        data=dict(run_id='mine',schema=1,valid=True,robots={'rover_a':[],'rover_b':[]})
        add_snapshot(data,'mine',poses)
        data.update(valid=False,error='Ground-truth collector stopped')
        data['robots']['rover_a']=[dict(stamp_ns=20,T_world_base=shifted(2).tolist())]
        add_snapshot(data,'mine',poses)
        self.assertEqual(list(poses['rover_a']),[20])
        with self.assertRaises(ValueError):
            add_snapshot(data,'other',poses)
        data['error']='Simulation time regressed; restart required'
        with self.assertRaises(ValueError):
            add_snapshot(data,'mine',poses)

    def test_historical_rolling_truth_is_not_extrapolated_or_claimed_as_full(self):
        with tempfile.TemporaryDirectory() as raw:
            path=Path(raw); (path/'world').mkdir()
            mounts={r:dict(camera_optical=dict(translation=[.1,0,0],quaternion_xyzw=[0,0,0,1]))
                    for r in ('rover_a','rover_b')}
            (path/'world'/'scene.json').write_text(json.dumps(dict(robots=mounts)))
            rows=[dict(stamp_ns=s,T_world_base=shifted(s/10).tolist()) for s in (10,20)]
            data=dict(run_id=path.name,schema=1,valid=False,error='Ground-truth collector stopped',
                      robots=dict(rover_a=rows,rover_b=[]))
            (path/'truth.json').write_text(json.dumps(data))
            frames={k:dict(robot_id='rover_a',stamp_ns=t) for k,t in [('before',5),('true',15),('after',25)]}
            backend=SimpleNamespace(keyframes=frames)
            result,scope,spans=load_truth(path,backend,'auto')
            self.assertEqual(set(result),{'true'})
            self.assertAlmostEqual(result['true'][0,3],1.6)
            self.assertEqual(scope,'saved_rolling_tail_only'); self.assertEqual(spans['rover_a'],[10,20])
            export=path/'probe-keyframe-truth.json'
            atomic_export(export,dict(schema=1,run_id='stale',frames={}))
            with self.assertRaises(FileExistsError): atomic_export(export,{'stale':False})
            with self.assertRaises(ValueError): load_truth(path,backend,'auto')  # Never silently fall back.

    def test_external_observer_interpolates_at_capture_then_applies_mount_without_extrapolation(self):
        poses = {"a": {10:shifted(1), 20:shifted(2)}}
        result = snapshot_for_frames({"f":("a",15), "later":("a",21)},poses,{"a":shifted(.1)})
        self.assertEqual(list(result),["f"])
        self.assertAlmostEqual(result["f"]["T_world_camera"][0][3],1.6)

    def test_two_distinct_graph_origins_and_abstention(self):
        graphs = {r:dict(aligned=True,T_world_submap=shifted(0)) for r in ("a","b")}
        frames = {r:dict(id=r,stamp_ns=1,source_id=r,submap_id=r,T_submap_camera=shifted(0)) for r in graphs}
        backend=SimpleNamespace(submaps=graphs,keyframes=frames)
        truth={"a":shifted(0),"b":shifted(9)}
        self.assertEqual(relative_errors(backend,truth)["translation_rmse_m"],9)
        graphs["b"]["T_world_submap"]=shifted(9)
        self.assertEqual(relative_errors(backend,truth)["translation_rmse_m"],0)
        graphs["b"]["aligned"]=False
        self.assertEqual(relative_errors(backend,truth),dict(pairs=0,translation_rmse_m=None,rotation_rmse_deg=None))
        self.assertEqual(relative_errors(backend,truth,{"start_ns":2,"end_ns":3})["pairs"],0)

    def test_source_direction_set_before_rolling_truth_filter(self):
        graphs = {r:dict(aligned=True,T_world_submap=shifted(0)) for r in ("a","b")}
        frames = {k:dict(id=k,stamp_ns=t,robot_id=r,source_id=r,submap_id=r,T_submap_camera=shifted(0))
                  for k,t,r in [('a0',1,'a'),('b1',10,'b'),('a1',12,'a')]}
        pairs=[]
        relative_errors(SimpleNamespace(submaps=graphs,keyframes=frames),{'a1':shifted(0),'b1':shifted(1)},
                        matched=pairs)
        self.assertEqual(pairs,[[['a','a1',12],['b','b1',10]]])

import unittest

import numpy as np

from inspect_landmark_dashboard import Inspector, timeline, rays, xyz, add_references


class ReplayTest(unittest.TestCase):
    def test_benchmark_assets_are_read_only_and_separate_from_recording(self):
        import json
        inspector = Inspector.__new__(Inspector)
        for ext, mime in (('css','text/css'), ('js','text/javascript'), ('json','application/json')):
            data, kind = inspector('/api/inspect/trajectories.'+ext)
            self.assertTrue(kind.startswith(mime))
            self.assertIsInstance(data, bytes)
        scenes = json.loads(data)
        self.assertEqual([d['id'] for d in scenes], [
            'kimera','kimera-centres','room0','room1','Office-2','Apart-0','Apart-2'])
        self.assertEqual([d['n'] for d in scenes], [32351,566,1500,1500,4325,7792,9516])
        for asset in ('trajectories.txt','../trajectories.js','index.html','trajectories.json/..'):
            with self.assertRaises(KeyError):
                inspector('/api/inspect/'+asset)

    def test_reference_requires_both_camera_ids_and_both_parts_after_scoring(self):
        table = {('a','b','s1','s2'):dict(geometry='support',label='agree')}
        pair = dict(sides=[dict(part='s1'),dict(part='s2')])
        payload = dict(ranked=False,pairs=[pair])
        add_references(payload, table,'a','b','Apart-0')
        self.assertNotIn('reference',pair)
        payload['ranked'] = True
        add_references(payload, table,'a','other','Apart-0')
        self.assertNotIn('reference',pair)
        add_references(payload, table,'a','b','Apart-0')
        self.assertEqual(pair.pop('reference')['kind'],'semantic')
        pair['sides'][1]['part']='s3'
        add_references(payload, table,'a','b','Apart-0')
        self.assertNotIn('reference',pair)

    def test_only_second_independent_pair_confirms(self):
        names = {name:i for i,name in enumerate("abcdef")}
        p = dict(rows=[["a","b",None],["c","d",None]],
                 queries=[["a","robot",["b","f"]],["c","robot",["d","e"]]],
                 fits=[dict(q=q,t=t,context={"veto":t=="e","deferred":t=="e"})
                       for q,t in ("ab","cd","ce")],
                 proofs=[dict(earlier=0,now=1)])
        events = timeline(p,names)
        self.assertEqual([e['state'] for e in events], ['later','failed','confirmed','deferred'])
        self.assertEqual(events[0]['other'],[2])
        self.assertEqual(events[2]['other'],[0])
        p['proofs'][0]['now'] = 0
        with self.assertRaises(ValueError):
            timeline(p,names)

    def test_identity_projection_and_missing_range(self):
        frame = dict(depth=np.ones((32,32)),rgb=np.ones((32,32,3),np.uint8),K=np.eye(3))
        data = rays(frame,frame,np.eye(4))
        uv = np.asarray(data['uv'])
        self.assertGreater(len(uv),0)
        np.testing.assert_array_equal(uv[:,:2],uv[:,2:])
        frame['depth'][:] = np.nan
        self.assertEqual(0,rays(frame,frame,np.eye(4))['count'])
        self.assertEqual(len(xyz(frame,500)[0]),0)

    def test_no_filesystem_routes(self):
        inspector = Inspector.__new__(Inspector)
        for route in ['../seal.json','room0/../../index','room0/camera/-1','room0/pair/CL/55555555']:
            with self.assertRaises(KeyError):
                inspector('/api/inspect/'+route)

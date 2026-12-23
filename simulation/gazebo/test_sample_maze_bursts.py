import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from sample_maze_bursts import BIN, WINDOW, ROBOTS, audit_opportunities, choose, make, paired, phase_counts


class SystematicMazeBurstTests(unittest.TestCase):
    def test_strict_window_and_cap_no_borrow_for_empty_bins(self):
        origin=1
        ticks=[origin+t for t in (0,1,2,3,WINDOW,BIN+WINDOW,2*BIN+1,2*BIN+5)]
        bins=choose(ticks,origin,origin+3*BIN)
        self.assertEqual([b['selected_ns'] for b in bins],[[1,2,3],[],[2*BIN+2,2*BIN+6],[]])
        self.assertEqual([b['in_window'] for b in bins],[4,0,2,0])
        self.assertTrue(bins[-1]['window_truncated_by_end'])

    def test_mismatch_and_duplicate_rejected(self):
        for broken in ([1,1],[1,3],[2,1]):
            m=dict(origin_ns=1,robots={r:[dict(stamp_ns=t,path=f'{r}/{t}.npz') for t in ts]
                                      for r,ts in zip(ROBOTS,([1,2],broken))})
            with self.assertRaises(ValueError):
                paired(m)

    def test_between_holds_counted_not_discarded(self):
        windows=[dict(id='first',start_ns=1,end_ns=4),dict(id='second',start_ns=8,end_ns=10)]
        c=phase_counts(windows,[1,5,7,9,11],[1,7,11])
        self.assertEqual([(i['source_pairs'],i['selected_pairs']) for i in c],[(0,0),(1,1),(2,1),(1,0),(1,1)])

    def test_receipt_hardlinks_and_immutable_source(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            src=root/'source'
            out=root/'subset'
            (src/'evaluation').mkdir(parents=True)
            def put(path,x):
                path.write_text(json.dumps(x))
            scene=root/'world.sdf'
            scene.write_text('<sdf/>')
            phases=[dict(id='start',kind='separate_start')]
            plan=hashlib.sha256(json.dumps(phases,sort_keys=True,separators=(',',':')).encode()).hexdigest()
            put(root/'scene.json',{'benchmark':dict(id='rendezvous_maze_v1',phases=phases,route_variant='test',route_sha256=plan)})
            win=dict(phases[0],start_ns=1,end_ns=BIN+4,completed=True)
            route=dict(status='completed',run_id=src.name,scenario_id='rendezvous_maze_v1',windows=[win])
            put(src/'evaluation'/'route.json',route)
            rows={r:[] for r in ROBOTS}
            for r in ROBOTS:
                (src/r).mkdir()
                (src/'evaluation'/r).mkdir()
                for t in [1,2,3,4,WINDOW+1,BIN+2]:
                    rel=f'{r}/{t}.npz'
                    rows[r].append(dict(stamp_ns=t,path=rel))
                    np.savez(src/rel,stamp_ns=np.int64(t),bgr=[0],depth=[0],K=np.eye(3),T_local_camera=np.eye(4))
                    # The rare object appears in a *dropped* exposure on A, and
                    # a kept exposure on B. It is an asynchronous missed opportunity.
                    marks=[4]
                    if (r,t) in [('rover_a',4),('rover_b',1)]: marks.append(5)
                    np.savez(src/'evaluation'/rel,labels=marks,T_world_camera=np.eye(4))
            meta=dict(schema=1,mode='isolated_gazebo_whole_maze',evaluation=dict(route='evaluation/route.json',
                      stride=4,instances={'4':'architecture/floor/parquet','5':'shelf/book'}),
                      robots=rows,origin_ns=1,scene=str(scene),world_sha256=hashlib.sha256(scene.read_bytes()).hexdigest(),
                      route_sha256=plan)
            put(src/'manifest.json',meta)
            m=make(src,out)
            self.assertEqual(m['sampling_stats']['selected_pairs'],4)
            self.assertEqual(m['sampling_stats']['pairs_outside_window'],1)
            self.assertEqual(m['sampling_stats']['pairs_beyond_cap'],1)
            self.assertTrue(os.path.samefile(src/'rover_a/1.npz',out/'rover_a/1.npz'))
            self.assertTrue(os.path.samefile(src/'evaluation/rover_a/1.npz',out/'evaluation/rover_a/1.npz'))
            self.assertTrue((src/'rover_b/4.npz').exists())
            self.assertFalse((out/'rover_b/4.npz').exists())
            self.assertEqual(m['source_manifest_sha256'],hashlib.sha256((src/'manifest.json').read_bytes()).hexdigest())
            score=audit_opportunities(src,out)
            self.assertEqual((score['all']['jointly_visible'],score['all']['simultaneously_visible']),(2,1))
            self.assertEqual(score['bursts']['structures'],1)
            self.assertEqual(score['bilateral_opportunities_omitted'],['shelf/book'])
            with self.assertRaises(FileExistsError):
                make(src,out)
            # Replace the receipt without altering bytes behind existing hardlinks.
            (src/'evaluation'/'route.json').unlink()
            put(src/'evaluation'/'route.json',dict(route,status='failed'))
            with self.assertRaisesRegex(ValueError,'incomplete route'):
                make(src,root/'bad')
            self.assertFalse((root/'bad').exists())


if __name__ == '__main__':
    unittest.main()

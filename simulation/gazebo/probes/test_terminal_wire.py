import unittest

import numpy as np

from test_terminal_eval import fixture
from terminal_wire import (FIFO, pack, unpack, split_pair, verify_split,
                           queries, Exchange, replay, judge, MODES, gray_packet, gray_frame)
from collab_scene_context import assess
from collab_retrieval_exchange import _Radio


class CompactTests(unittest.TestCase):
    def test_exact_directional_conflicts(self):
        from test_terminal_eval import frame
        a,b = frame('a1'), frame('b2')
        for f in (a,b):
            f['K'][:2,2] = [32.,24.]
        b['depth'] *= 1.8
        for i,x in enumerate((-.47,0.,.47)):
            pts = np.array([[x+dx,y,1.] for dx in np.linspace(-.04,.04,5)
                            for y in np.linspace(-.05,.05,6)])
            a['surfaces'].append(dict(points_camera=pts,entity_id='n'+str(i),quality=.8))
        I = np.eye(4)
        for k in range(3):
            direct = assess(a,b,I)
            self.assertEqual(split_pair(a,b,unpack(pack(a)),unpack(pack(b)),I),
                             (direct['veto'],direct['tested'],direct['conflicts']))
            if k==0:
                self.assertTrue(direct['veto'])
                b['depth'][:,:14] = np.nan
            else:
                self.assertFalse(direct['veto'])
                a['depth'][20:,15:] = np.inf

    def test_all_arms_same_fixture_and_reduced_jobs(self):
        frames,grid = fixture()
        checks = verify_split(frames,grid)
        for f in frames:
            packet = gray_packet(dict(f,calibration_id='camera'))
            checks[2][f['id']]['gray'] = len(packet)
            self.assertTrue(np.array_equal(gray_frame(packet)['depth'],f['depth']))
        labels = {f['id']:dict(T_world_camera=f['T_local_camera']) for f in frames}
        rows = replay(frames,grid,*checks,rates=[1_000_000])
        result = judge(rows,frames,grid,labels)
        self.assertEqual(len(result),3*len(MODES))
        for r in result:
            self.assertEqual(r['final']['correct_first'],1)
            self.assertEqual(r['final']['wrong_first'],0)
            self.assertEqual(r['total_bytes'],sum(r['by_kind'].values()))
        arms = {r['mode']:r for r in result if r['n']==4}
        full,raw,pair,pull,split,fleet,mutual = [arms[m] for m in MODES[:7]]
        self.assertEqual(full['scheduled'],split['scheduled'])
        self.assertLess(fleet['scheduled'],split['scheduled'])
        self.assertLessEqual(mutual['scheduled'],fleet['scheduled'])
        self.assertGreater(mutual['by_kind']['choices'],fleet['by_kind']['choices'])
        self.assertNotIn('sparse_request',raw['by_kind'])
        self.assertIn('sparse_request',split['by_kind'])
        self.assertIn('gray',arms['gray_fleet2']['by_kind'])
        self.assertNotIn('image',arms['gray_fleet2']['by_kind'])
        self.assertEqual(arms['gray_fleet2']['scheduled'],fleet['scheduled'])
        frames[0]['depth'][0,0] = 2.00025
        with self.assertRaises(ValueError):
            gray_packet(frames[0])

    def test_no_context_spend_after_failures(self):
        frames,grid = fixture()
        sizes = {f['id']:dict(image=1000) for f in frames}
        runner = Exchange(frames,'split',500_000,{}, {},sizes)
        r = runner.run(queries(frames))
        self.assertFalse(any('sparse' in k for k in r['by_kind']))

    def test_fifo_accounts_native_framing_and_fragmentation(self):
        radio = _Radio(500_000,[],None,None)
        fifo = FIFO(500_000)
        for n in [0,1180,1200,1201,2201,10242]:
            radio.send(0.,'a','b','test','q',bytes(n))
            fifo.send(0.,'a','test','q',n,None)
            self.assertEqual(fifo.by_kind,radio.by_kind)
            self.assertAlmostEqual(fifo.free,radio.free)

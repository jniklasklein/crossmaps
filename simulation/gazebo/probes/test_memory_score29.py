import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import memory_score29 as judge
from scene_replay27 import dump, digest


class MemoryScoring(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(id=f'{r}{i}', robot_id=r, index=i, arrival_s=float(i))
                       for i in range(3) for r in 'ab']
        self.poses = {r:np.repeat(np.eye(4)[None],3,axis=0) for r in 'ab'}
        self.T = np.eye(4).tolist()
        pred = dict(queries=[q for i in range(3)
                             for q in ([f'a{i}','b',[f'b{i}']],[f'b{i}','a',[]])],
                    poses={f['id']:self.T for f in self.frames}, components=[['a'],['b']],
                    fits=[], proofs=[], rows=[], bytes=40, wire=dict(directory=40), stats={})
        self.preds = {k:copy.deepcopy(pred) for k in judge.ARMS}
        self.preds['Q']['modes'] = [[q,r,r+q[1:],[]] for q,r,_ in pred['queries']]

    def fit(self, arm, index, T=None):
        p = self.preds[arm]
        q,t = f'a{index}',f'b{index}'
        T = self.T if T is None else T
        p['fits'].append(dict(q=q,t=t,T=T,context=None))
        p['rows'].append([q,t,T])

    def test_matched_contrasts_and_caps_are_independent(self):
        self.fit('A', 0)
        self.fit('H', 0)
        self.fit('H', 1)
        self.fit('Q', 1)
        self.fit('QL', 2)
        judge._validate(self.frames, self.preds)
        row = judge._indoor(self.preds, self.frames, self.poses, self.poses)
        self.assertEqual(row['changes']['A-H'], dict(gained=1, lost=0, both=1))
        self.assertEqual(row['changes']['H-Q'], dict(gained=0, lost=1, both=1))
        self.assertEqual(row['changes']['A-Q'], dict(gained=1, lost=1, both=0))
        self.assertEqual(row['changes']['AL-QL'], dict(gained=1, lost=0, both=0))
        self.assertEqual(row['changes']['AL-HL'], dict(gained=0, lost=0, both=0))
        self.assertEqual(row['changes']['HL-QL'], dict(gained=1, lost=0, both=0))
        self.assertEqual(judge.totals([row,row])['changes']['AL-QL']['gained'],2)

    def test_coarse_placement_uses_both_local_exposures_and_scores_top1_vs_any(self):
        def x(d):
            T = np.eye(4)
            T[0,3] = d
            return T
        wrong_angle = x(3.5)
        wrong_angle[:2,:2] = [[0,-1],[1,0]]
        counts = judge._placement_scores(
            [['a','peer','b',[x(3.8).tolist(),x(3.5).tolist()]],
             ['a','peer','b',[wrong_angle.tolist()]],['a','peer','b',[]]],
            {'a':x(2.5),'b':x(-1)}, {'a':x(8),'b':x(1)})
        self.assertEqual(counts, dict(queries=3,placed=2,multiple=1,
                                     top1_10cm_5deg=0,any_10cm_5deg=1,
                                     top1_50cm_15deg=1,any_50cm_15deg=1))

    def test_coarse_placement_inventory_and_anchors(self):
        modes = self.preds['Q']['modes']
        for bad in (['a0','b','b1',[]], ['a0','b','b0',[self.T]*4]):
            modes[0] = bad
            with self.assertRaisesRegex(ValueError, 'anchor'):
                judge._validate(self.frames,self.preds)
        del modes[0]
        with self.assertRaisesRegex(ValueError, 'Mode inventory'):
            judge._validate(self.frames,self.preds)

    def test_selected_optical_axes_include_zero_roll_reversals_and_boundaries(self):
        truth = {'q':np.eye(4), 'rolled':np.diag([-1.,-1.,1.,1.])}
        for deg in (0,45,90,135,180):
            c,s = np.cos(np.radians(deg)),np.sin(np.radians(deg))
            truth[str(deg)] = np.array([[c,0,s,0],[0,1,0,0],[-s,0,c,0],[0,0,0,1]])
        pred = dict(queries=[['q','b',['0','rolled']], ['q','c',['45','90']],
                             ['q','d',['135','180']]],
                    rows=[['q',t,np.linalg.inv(truth[t])] for t in ('0','rolled','45','180')])
        pred['rows'].append(['q','135',np.eye(4)])  # wrong kept fit; 90° is not kept
        bins,hits = judge._viewpoints(pred, truth)
        self.assertEqual(bins['0_45'], dict(checks=2,correct=2,wrong=0,hits=1))
        self.assertEqual(bins['45_90'], dict(checks=1,correct=1,wrong=0,hits=1))
        self.assertEqual(bins['90_135'], dict(checks=1,correct=0,wrong=0,hits=0))
        self.assertEqual(bins['135_180'], dict(checks=2,correct=1,wrong=1,hits=1))
        self.assertEqual(hits,{('q','b'),('q','c'),('q','d')})
        pred['rows'].append(['q','90',np.linalg.inv(truth['90'])])
        bins,unique = judge._viewpoints(pred,truth)
        self.assertEqual(bins['90_135']['hits'],1)
        self.assertEqual(unique,hits)

    def test_viewpoint_and_packet_counters_sum_within_cohort(self):
        self.fit('H',0)
        self.preds['H']['stats'] = {'placed':3,'changed_paid':1}
        row = judge._indoor(self.preds,self.frames,self.poses,self.poses)
        totals = judge.totals([row,row])['arms']['H']
        self.assertEqual(totals['stats'],dict(placed=6,changed_paid=2))
        self.assertEqual(totals['viewpoints']['0_45'],dict(checks=6,correct=2,wrong=0,hits=2))

    def test_connection_and_disconnected_team_are_not_pooled_as_success(self):
        self.fit('Q',0)
        self.fit('Q',1)
        p = self.preds['Q']
        p.update(components=[['a','b']],proofs=[dict(earlier=0, now=1)])
        linked = judge._indoor(self.preds, self.frames, self.poses, self.poses)
        self.assertEqual(linked['arms']['Q']['full']['team_m'],0.)
        p.update(components=[['a'],['b']],proofs=[])
        isolated = judge._indoor(self.preds, self.frames, self.poses, self.poses)
        self.assertIsNone(isolated['arms']['Q']['full']['team_m'])
        totals = judge.totals([linked,isolated])['arms']['Q']
        self.assertIsNone(totals['team_m'])
        self.assertEqual((totals['connected'], totals['supported']), (1,1))

    def test_twin_exclusion_does_not_infer_true_links(self):
        self.fit('Q',0)
        self.fit('Q',1)
        self.preds['Q'].update(components=[['a','b']],proofs=[dict(earlier=0,now=1)])
        bounds = {f['id']:(np.array([0.,0.]), .1) for f in self.frames}
        unknown = judge._negative(self.preds, self.frames, bounds)
        self.assertEqual(unknown['arms']['Q']['proofs'], dict(correct=0,wrong=0,unknown=1))
        bounds['b1'] = (np.array([3., 0.]), .1)
        wrong = judge._negative(self.preds, self.frames, bounds)
        totals = judge.totals([unknown, wrong])
        self.assertEqual(totals['arms']['Q']['wrong_links'],1)
        self.assertEqual(totals['arms']['Q']['first'], dict(correct=0,wrong=1,unknown=1))
        self.assertIsNone(totals['possible_pairs'])
        self.assertIsNone(totals['changes'])
        self.assertNotIn('team_m',totals['arms']['Q'])
        positive = judge._indoor(self.preds,self.frames,self.poses,self.poses)
        with self.assertRaisesRegex(ValueError,'pool'):
            judge.totals([positive,unknown])

    def test_fails_closed_on_wire_error_future_target_or_query_omission(self):
        over = judge.PER_VIEW*len(self.frames)+1
        for edit in (dict(bytes=44),dict(bytes=over,wire=dict(directory=over)),
                     dict(queries=[['a0','b',['b1']]]),dict(queries=[]),
                     dict(fits=[dict(q='a1',t='b0',T=self.T)])):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                judge._validate(self.frames, {**self.preds,'QL':dict(self.preds['QL'],**edit)})

    def test_require_even_empty_queries_for_tied_peers_but_never_for_future_peers(self):
        changed = json.loads(json.dumps(self.preds,sort_keys=True))
        judge._validate(self.frames,changed)
        for p in changed.values():
            del p['queries'][1]
        del changed['Q']['modes'][1]
        with self.assertRaisesRegex(ValueError,'opportunities'):
            judge._validate(self.frames, changed)
        # Robot b published before robot a; the first empty b→a query is no
        # longer an opportunity. The same schedule should now be legal.
        self.frames[1]['arrival_s'] = -.1
        judge._validate(self.frames, changed)
        changed['H']['queries'][-2][2] = ['b0','b1','b2']
        with self.assertRaisesRegex(ValueError, 'candidate'):
            judge._validate(self.frames, changed)

    def test_prediction_seal_covers_code_all_six_arms_and_contents(self):
        with tempfile.TemporaryDirectory() as work:
            path = Path(work)
            for arm,pred in self.preds.items():
                dump(path/(arm+'.json'),pred)
            seal = dict(name=path.name,code={},hashes={a:digest(path/(a+'.json')) for a in self.preds})
            dump(path/'seal.json',seal)
            self.assertEqual(judge._read(path,{})[2],self.preds)
            with self.assertRaisesRegex(ValueError,'inventory'):
                judge._read(path,{'changed':True})
            (path/'QL.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Changed prediction'):
                judge._read(path,{})
            del seal['hashes']['QL']
            (path/'seal.json').write_text(json.dumps(seal))
            with self.assertRaisesRegex(ValueError,'inventory'):
                judge._read(path,{})

    def test_last_missing_clip_stops_before_reference_join(self):
        missing = list(judge.twins.CLIPS)[-1]
        def read(path, code):
            if path.name == missing:
                raise FileNotFoundError(missing)
            return dict(inputs={}), 'hash', self.preds
        with (patch.object(judge,'_read',side_effect=read),
              patch.object(judge,'stream',return_value=(self.frames,self.poses,{})),
              patch.object(judge.twins,'load',return_value=(self.frames,{},{})),
              patch.object(judge,'reference') as truth,
              patch.object(judge.twins,'negative_bounds') as bounds):
            with self.assertRaises(FileNotFoundError):
                judge._sealed(Path('.'),Path('.'),{})
            truth.assert_not_called()
            bounds.assert_not_called()


if __name__ == '__main__':
    unittest.main()

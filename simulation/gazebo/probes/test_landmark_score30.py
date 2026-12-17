import copy
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import landmark_score30 as j
from scene_replay27 import dump, digest


class LandmarkScoring(unittest.TestCase):
    def setUp(self):
        self.frames = [dict(id=f'{r}{i}', robot_id=r, index=i, arrival_s=float(i))
                       for i in range(3) for r in 'ab']
        self.poses = {r:np.repeat(np.eye(4)[None],3,axis=0) for r in 'ab'}
        self.T = np.eye(4).tolist()
        queries = [[f'{p}{i}',r,([f'b{i}']+(['b0'] if i==2 else [])) if p=='a' else []]
                   for i in range(3) for p,r in ('ab','ba')]
        fits = [dict(q='a'+i,t='b'+i,T=self.T,context=dict(veto=False)) for i in '01']
        pred = dict(queries=queries, poses={f['id']:self.T for f in self.frames},
                    components=[['a','b']], proofs=[dict(earlier=0,now=1)],
                    fits=fits, rows=[[f['q'],f['t'],f['T']] for f in fits],
                    bytes=40, wire=dict(directory=40), stats={})
        self.preds = {k:copy.deepcopy(pred) for k in j.ARMS}

    def remove(self, arm, n):
        p = self.preds[arm]
        p['fits'][n]['context'].update(veto=True,deferred=arm in ('S','X'))
        del p['rows'][n]
        p.update(components=[['a'],['b']],proofs=[])

    def test_equal_packets_different_hits_and_deferred_proofs(self):
        for k in ('G','S'):
            p = self.preds[k]
            p['queries'][4][2][1] = 'b1'
            p['fits'].append(dict(q='a2',t='b1',T=self.T,context=dict(veto=False)))
            p['rows'].append(['a2','b1',self.T])
        self.remove('S',0)
        self.remove('X',1)
        j._validate(self.frames,self.preds)
        result = j._indoor(self.preds,self.frames,self.poses,self.poses)
        self.assertEqual(set(result['changes']), set(j.CONTRASTS))
        self.assertEqual(result['changes']['CL-G'],dict(gained=1,lost=0,both=2))
        self.assertEqual(result['changes']['P-G'],dict(gained=1,lost=0,both=2))
        self.assertEqual(result['changes']['G-S'],dict(gained=0,lost=1,both=2))
        self.assertEqual(result['changes']['W-X'],dict(gained=0,lost=1,both=1))
        agg = j.totals([result,result])
        self.assertEqual(agg['veto_effect']['G-S'],dict(correct=2,unknown=0,wrong=0))
        self.assertEqual(agg['arms']['G']['hits'],6)
        self.assertEqual(agg['arms']['S']['hits'],4)
        self.assertIsNone(agg['arms']['X']['team_m'])
        self.assertEqual(agg['arms']['W']['team_m'],0.)

    def test_wrong_and_unknown_twin_proofs_are_not_combined(self):
        self.remove('W',0)
        self.preds['X'] = copy.deepcopy(self.preds['W'])
        j._validate(self.frames,self.preds)
        bounds = {f['id']:(np.array([0.,0.]), .1) for f in self.frames}
        unknown = j.prior._negative(self.preds,self.frames,bounds)
        bounds['b1'] = (np.array([3., 0.]), .1)
        wrong = j.prior._negative(self.preds,self.frames,bounds)
        agg = j.totals([unknown,wrong])
        self.assertIsNone(agg['changes'])
        self.assertEqual(agg['veto_effect']['U-W'],dict(correct=0,unknown=1,wrong=1))
        self.assertEqual(agg['arms']['U']['wrong_links'],1)
        self.assertEqual(agg['arms']['W']['wrong_links'],0)
        self.assertNotIn('team_m',agg['arms']['W'])

    def test_unpaid_first_slot_allows_only_a_paid_runner_up_to_change(self):
        for a in j.CAPPED:
            self.preds[a]['queries'][4][2] = ['b0']
        self.preds['P']['queries'][4][2] = ['b1']
        j._validate(self.frames,self.preds)
        self.preds['P']['queries'][4][2] = ['b2']
        with self.assertRaisesRegex(ValueError,'second check'):
            j._validate(self.frames,self.preds)

    def test_swap_cannot_borrow_geometry_only_or_unseen_context(self):
        for p in self.preds.values():
            del p['fits'][1]
            del p['rows'][1]
            p.update(components=[['a'],['b']],proofs=[])
        self.preds['P']['queries'][4][2][1] = 'b1'
        with self.assertRaisesRegex(ValueError,'cached'):
            j._validate(self.frames,self.preds)

    def test_unequal_cost_first_choice_future_or_invalid_inventory_rejected(self):
        for arm,edit in [('P',dict(bytes=44,wire=dict(directory=44))),
                         ('X',dict(bytes=40,wire=dict(directory=30,geometry=10))),
                         ('CL',dict(queries=[])), ('S',dict(proofs=[dict(earlier=-1,now=1)])),
                         ('W',dict(rows=[])), ('G',dict(fits=[])),
                         ('P',dict(fits=[dict(q='a1',t='b0',T=self.T)]))]:
            with self.subTest(arm=arm,edit=edit), self.assertRaises(ValueError):
                j._validate(self.frames,dict(self.preds,**{arm:dict(self.preds[arm],**edit)}))
        for query,targets in [(0,['b1']), (4,['b1','b0']), (4,['b2'])]:
            changed = copy.deepcopy(self.preds)
            changed['P']['queries'][query][2] = targets
            with self.assertRaises(ValueError):
                j._validate(self.frames,changed)

    def test_reject_undocumented_deferral(self):
        self.remove('X',0)
        self.preds['X']['fits'][0]['context']['deferred'] = False
        with self.assertRaisesRegex(ValueError,'deferral'):
            j._validate(self.frames,self.preds)

    def test_silence_without_veto_cannot_count_as_removed_proof(self):
        self.preds['W']['proofs'] = []
        with self.assertRaisesRegex(ValueError,'not explained'):
            j._validate(self.frames,self.preds)

    def test_seal_binds_all_eight_predictions_and_code(self):
        with tempfile.TemporaryDirectory() as work:
            folder = Path(work)
            for arm,pred in self.preds.items():
                dump(folder/(arm+'.json'),pred)
            hashes = {a:digest(folder/(a+'.json')) for a in self.preds}
            dump(folder/'seal.json',dict(name=folder.name,code={},hashes=hashes))
            self.assertEqual(j._read(folder,{})[2],self.preds)
            with self.assertRaisesRegex(ValueError,'inventory'):
                j._read(folder,dict(edit=True))
            (folder/'X.json').write_text('{}')
            with self.assertRaisesRegex(ValueError,'Changed prediction'):
                j._read(folder,{})

    def test_missing_last_clip_fails_before_ground_truth(self):
        missing = list(j.twins.CLIPS)[-1]
        def read(path, code):
            if path.name == missing:
                raise FileNotFoundError(missing)
            return dict(inputs={}), 'hash', self.preds
        with (patch.object(j,'_read',side_effect=read),
              patch.object(j,'stream',return_value=(self.frames,self.poses,{})),
              patch.object(j.twins,'load',return_value=(self.frames,{},{})),
              patch.object(j,'reference') as truth,
              patch.object(j.twins,'negative_bounds') as bounds):
            with self.assertRaises(FileNotFoundError):
                j._sealed(Path('.'),Path('.'),{})
            truth.assert_not_called()
            bounds.assert_not_called()


if __name__ == '__main__':
    unittest.main()

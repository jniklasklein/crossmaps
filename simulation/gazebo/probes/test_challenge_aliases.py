from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import challenge_aliases as aliases
from test_s3e_replay import view


def grid(frames):
    return {(i,j):dict(key=(x['id'],y['id']),ok=False)
            for i,x in enumerate(frames) for j,y in enumerate(frames[:i])
            if x['robot_id']!=y['robot_id']}


class TestAliases(unittest.TestCase):
    def test_interleaving_and_local_indices(self):
        frames = [view(i,r,x) for i,(r,x) in enumerate(
            [('rover_a',0),('rover_b',0),('rover_a',.2),('rover_c',0),
             ('rover_a',6),('rover_a',.3),('rover_b',.2)])]
        result = list(aliases.cases(frames,grid(frames)))
        self.assertEqual(len(result),5)  # two A visits × B,C; B vs C
        self.assertEqual(len({name for name,*_ in result}),len(result))
        for _,subset,bank,order in result:
            self.assertEqual(bank,grid(subset))
            self.assertEqual(len(set(aliases.e9.sparse.clusters(subset))),2)
            self.assertTrue(order.keys() <= bank.keys())
            self.assertEqual(list(order.values()),list(range(len(order))))
        _,subset,bank,order = result[0]
        self.assertEqual([x['id'] for x in subset],['0','1','2','5','6'])
        self.assertEqual(len(bank),6)
        self.assertEqual(len(order),5)  # latest B can only query two A frames

    def test_does_not_skip_missing_measurements_or_mix_visits(self):
        frames = [view(i,r,x) for i,(r,x) in enumerate(
            [('rover_a',0),('rover_b',0),('rover_a',3),('rover_a',6)])]
        with self.assertRaises(KeyError):
            list(aliases.cases(frames[:2],{}))
        with self.assertRaisesRegex(ValueError,'Nontransitive'):
            list(aliases.cases(frames,grid(frames)))

    def test_annex_archive_first_no_labels_in_data_or_rank(self):
        q = [dict(view(0,'rover_a',0),block=0)]
        p = [dict(view(i,'rover_b',0),block=i//4) for i in range(1,6)]
        labels = {f['id']:{'T_world_camera':np.eye(4)} for f in p+q}
        bank = {(row['id'],col['id']):dict(ok=False) for row in q for col in p}
        with patch.object(aliases,'_annex_inputs',return_value=(None,bank,q,p,labels)):
            cases = list(aliases.annex_cases(Path('inputs')))
            self.assertEqual(len(cases),2)
            for _,frames,raw,order,ref in cases:
                self.assertEqual(frames[-1]['robot_id'],'rover_a')
                self.assertEqual([v['arrival_s'] for v in frames],list(range(len(frames))))
                self.assertEqual(len({v['block'] for v in frames[:-1]}),1)
                self.assertFalse(any('T_world_camera' in f for f in frames))
                self.assertEqual(set(ref),{v['id'] for v in frames})
                self.assertEqual(len(raw),len(frames)-1)
                self.assertEqual(len(order),2)
            bank.pop(('0','1'))
            with self.assertRaisesRegex(ValueError,'additional Annex'):
                list(aliases.annex_cases(Path('inputs')))
            with tempfile.TemporaryDirectory() as tmp:
                cache = Path(tmp)/'existing.json'
                cache.touch()
                with self.assertRaises(FileExistsError):
                    aliases.supplement(Path('inputs'),cache)

    def test_unrelated_bank_rejected(self):
        with self.assertRaisesRegex(ValueError,'Unexpected Annex'):
            aliases._remaining({('other','survey'): {}},[],[])

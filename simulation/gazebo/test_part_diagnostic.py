import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent/'probes'))
from oracle_parts_diagnostic import oracle_ids
from score_entities import BACKGROUND, shadow_part_summary


class PartDiagnosticTests(unittest.TestCase):
    def test_oracle_only_assigns_known_instances_with_source_private_names(self):
        specs = [('a','t',None,'box'), ('a','t','3','box'), ('b','s','7','box'),
                 ('a','t','4',None), ('a','t','8',BACKGROUND), ('a','new','3','box')]
        rows = [dict(robot=r, session=s, raw_sid=str(i), frame=str(i), raw_eid=e, truth=t)
                for i,(r,s,e,t) in enumerate(specs)]
        partial=oracle_ids(rows,{},False)
        self.assertEqual(set(partial), {('1','1'),('2','2'),('5','5')})
        self.assertEqual(len(set(partial.values())),3)
        full=oracle_ids(rows,{},True)
        self.assertEqual(full[('0','0')], full[('1','1')])
        self.assertFalse(any('box' in i for i in full.values()))

    def test_shadow_summary_excludes_raw_captures_and_undefined_is_not_zero(self):
        self.assertIsNone(shadow_part_summary(None))
        arm=dict(shared=dict(correct_links=1, wrong_links=0, recovered_names=['chair']),
                 pooled_local=dict(correct_pairs=5,predicted_same_pairs=7,true_same_pairs=10))
        self.assertEqual(shadow_part_summary(dict(arms=dict(guarded=arm,baseline=arm)))['guarded'],
             dict(correct_links=1,wrong_links=0,correct_pairs=5,predicted_same_pairs=7,true_same_pairs=10))

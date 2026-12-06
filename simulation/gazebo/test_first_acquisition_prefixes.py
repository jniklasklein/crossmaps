from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from score_first_acquisition_prefixes import grade_prefix


class FirstAcquisitionJudge(unittest.TestCase):
    def test_duplicates_and_occupied_endpoints_are_not_new_objects(self):
        names={'a':'can','b':'can','c':'can','d':'can','e':'pot','f':'pot','g':'pot','h':'pot'}
        src={u:'rover_a' if u in 'aceg' else 'rover_b' for u in names}
        scored,new,wrong=grade_prefix([('a','d'),('c','d'),('e','f'),('g','h'),('g','unknown'),('c','h')],
                                      {'a':'group','b':'group'},names,src)
        self.assertNotIn(('a','d'),scored)
        self.assertEqual(new,['pot'])
        self.assertEqual(scored['g','unknown'],'ungraded')
        self.assertEqual(wrong,[['can','pot']])

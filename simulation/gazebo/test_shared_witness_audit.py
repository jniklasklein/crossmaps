import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from audit_shared_witnesses import BACKGROUND, link_class, selected


class WitnessAuditTests(unittest.TestCase):
    def test_prefer_same_first_open_witness_as_dashboard(self):
        views=[dict(frame_id='z',projected_points=20),dict(frame_id='y',projected_points=0),
               dict(frame_id='x',projected_points=7)]
        self.assertEqual(selected(dict(views=views, distinct_pair=['y','x'])),views[2])
        self.assertEqual(selected(dict(views=views, distinct_pair=[])),views[0])
        self.assertIsNone(selected(dict(views=[],distinct_pair=[])))

    def test_unknown_and_structure_do_not_earn_object_credit(self):
        self.assertEqual(link_class(None,BACKGROUND),'unscored')
        self.assertEqual(link_class(BACKGROUND,BACKGROUND),'structure_only')
        self.assertEqual(link_class('book_1','book_2'),'different')
        self.assertEqual(link_class('bookcase','bookcase'),'same_object')

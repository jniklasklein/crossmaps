from itertools import combinations
import unittest

import numpy as np

from terminal_capture import ROUTES, batches
from terminal_world import STOPS


class SurveyTest(unittest.TestCase):
    def test_six_separate_rendezvous(self):
        meetings = []
        self.assertEqual(len({r[0] for r in ROUTES.values()}),4)
        self.assertEqual(set().union(*ROUTES.values()),set(range(24)))
        for a,b in combinations(ROUTES.values(),2):
            site, = set(a).intersection(b)
            self.assertNotEqual(a.index(site),b.index(site))
            meetings.append(site)
        self.assertEqual(sorted(meetings),list(range(0,24,4)))

    def test_stable_stops_and_independent_slots(self):
        sites = [dict(id=i,poses=np.asarray(STOPS)) for i in range(24)]
        survey = list(batches(sites))
        self.assertEqual(sum(map(len,survey)),120)
        slots = set()
        for step,(batch,replay) in enumerate(zip(survey,batches(sites))):
            self.assertEqual(len(batch),4 if step<28 else 2)
            for key,(site,pose,slot) in batch.items():
                self.assertEqual(ROUTES[key][step//4],site['id'])
                self.assertTrue(np.array_equal(pose,replay[key][1]))
                slots.add(slot)
        self.assertEqual(len(slots),120)

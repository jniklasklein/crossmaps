"""Only wire-format inputs may decide the ranking at the archive."""
import unittest

from annex_remote import Remote, encode, grade_delivery, _GlobalIndex, Library
from annex_score import rank, MODES
from test_annex_score import frame


class RemoteTest(unittest.TestCase):
    def setUp(self):
        self.queries = [frame('q'+str(i),'rover_a',0) for i in range(3)]
        self.targets = [frame('t'+str(i),axis=i) for i in range(6)]
        self.library = Library()
        self.images = _GlobalIndex()
        for f in self.targets:
            self.images.add(f)
            self.library.add(f)
        self.sizes = {f['id']:100000 for f in self.targets}

    def test_arrival_order_and_shared_fetch(self):
        oracle = rank(self.queries,self.targets)
        for mode in MODES:
            with self.subTest(mode=mode):
                bank = self.images if mode=='global' else getattr(self.library,mode)
                run = Remote(100_000,self.sizes,mode,bank)
                run.search(self.queries)
                self.assertEqual(list(run.top),[f['id'] for f in self.queries])
                self.assertEqual(run.top,{q:ts[:2] for q,ts in oracle[mode]['ranks'].items()})
                self.assertEqual(run.radio.delivered['query'], 3)
                self.assertEqual(run.radio.delivered['choices'], 3)
                self.assertEqual(run.radio.delivered['evidence'],len(run.cache))
                self.assertLess(len(run.cache),len(run.checks))
                self.assertEqual(run.radio.delivered['report'],len(run.checks))
                with self.assertRaisesRegex(ValueError,'rank or order'):
                    grade_delivery(run,{'top2':{}},{})

    def test_mismatched_message_id(self):
        receiver = Remote(100_000,self.sizes,'global',self.images)
        with self.assertRaisesRegex(ValueError,'Mislabeled'):
            receiver.b.receive(0,'query',receiver.a.source_id,'wrong',
                               encode(self.queries[0],'global'))

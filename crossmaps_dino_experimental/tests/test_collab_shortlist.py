import unittest

from collab_object_retrieval import _encode
from collab_dual_shortlist import DualShortlist
from collab_retrieval_exchange import _GlobalIndex
from collab_shortlist import Shortlist
from test_collab_object_retrieval import frame, patch


def packets(robot, key, vector, *parts, space='s'):
    row = frame(key, *parts, robot=robot, space=space)
    row['global_descriptor'] = vector
    index = _GlobalIndex()
    index.add(row)
    return index.encode(key), _encode(row)


class ShortlistTests(unittest.TestCase):
    def setUp(self):
        self.own = Shortlist()
        self.peer = Shortlist()
        self.own.add_encoded(*packets('A', 'a', [1.,0.], patch('a')))

    def test_graph_can_rerank_but_not_escape_shortlist(self):
        self.peer.add_encoded(*packets('B', 'similar', [1.,0.], patch('b', 1)))
        self.peer.add_encoded(*packets('B', 'right', [.9,.1], patch('c')))
        self.assertEqual(self.own.rank('a',self.peer,1)[0][0], 'similar')
        self.assertEqual(self.own.rank('a',self.peer,2)[0][0], 'right')

    def test_fallback_preserves_tie_order_and_excludes_invalid_vectors(self):
        for i in reversed(range(70)):
            self.peer.add_encoded(*packets('B', str(i), [1.,0.]))
        for wire in [packets('B','-x',[1.]), packets('B','-y',[0.,0.]),
                     packets('B','-z',[1.,0.],space='new')]:
            self.peer.add_encoded(*wire)
        expected = sorted(str(i) for i in range(70))
        self.assertEqual([k for k,_ in self.own.rank_global('a',self.peer)], expected)
        self.assertEqual([k for k,_ in self.own.rank('a',self.peer)], expected[:16])
        self.assertEqual(self.own.rank('a',self.own), [])

    def test_mixed_packets_and_repeats_rejected(self):
        glob, graph = packets('B','b',[1.,0.])
        with self.assertRaises(ValueError):
            self.peer.add_encoded(glob, packets('B','c',[1.,0.])[1])
        self.peer.add_encoded(glob, graph)
        with self.assertRaises(ValueError):
            self.peer.add_encoded(glob, graph)
        with self.assertRaises(ValueError):
            self.own.rank('a',self.peer,0)

    def test_patch_can_nominate_outside_image_top16_at_equal_budget(self):
        own, peer = DualShortlist(), DualShortlist()
        own.add_encoded(*packets('A','a',[1.,0.],patch('object')))
        for i in range(140):
            peer.add_encoded(*packets('B',str(i),[1.,0.],patch('else',1)))
        peer.add_encoded(*packets('B','distant',[0.,1.],patch('peer')))
        self.assertEqual(own.rank_global('a',peer)[-1][0], 'distant')
        selected = own.rank('a',peer)
        self.assertEqual(selected[0][0], 'distant')
        self.assertEqual(len({k for k,_ in selected}),16)
        self.assertEqual(own.rank('a',own),[])

    def test_empty_patches_leave_image_order_and_no_cross_encoder_voting(self):
        own, peer = DualShortlist(), DualShortlist()
        own.add_encoded(*packets('A','a',[1.,0.],patch('object')))
        peer.add_encoded(*packets('B','b',[.5,.9]))
        peer.add_encoded(*packets('B','c',[1.,0.]))
        peer.add_encoded(*packets('B','x',[1.,0.],patch('object'),space='other'))
        self.assertEqual([k for k,_ in own.rank('a',peer)],['c','b'])

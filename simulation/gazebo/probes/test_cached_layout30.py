"""Safety properties for the fixed-expenditure view selector."""
import unittest
from unittest.mock import Mock, patch

import numpy as np

from collab_cached_layout30 import Placement, describe, rerank
from collab_distributed29 import Wallet
from landmark_replay30 import challenge


def pose(dx):
    p = np.eye(4)
    p[0,3] = dx
    return p


def view(dx=0., z=2.):
    return describe(dict(K=np.array([[80.,0.,80.],[0.,80.,60.],[0.,0.,1.]]),
                         T_local_camera=pose(dx), depth=np.full((120,160),z)))


def fit(dx, veto=False):
    return dict(T=pose(dx),context=dict(veto=veto))


class CachedLayoutTest(unittest.TestCase):
    def test_transform_chain_and_veto(self):
        h = Placement()
        h.add('q','t',pose(3),pose(4),fit(.5,True))
        self.assertIsNone(h.predict(pose(9)))
        h.add('q','t',pose(3),pose(4),fit(.5))
        np.testing.assert_allclose(h.predict(pose(9)),pose(1.5))

    def test_repeated_target_cannot_outvote_incompatible_place(self):
        h = Placement()
        for i in range(4):
            h.add(i,'t',pose(0),pose(0),fit(0))
        h.add(5,'v',pose(0),pose(0),fit(8))
        self.assertIsNone(h.predict(pose(0)))
        h.add(6,'w',pose(0),pose(0),fit(8))
        np.testing.assert_allclose(h.predict(pose(0)),pose(8))

    def test_visibility_uses_both_depth_and_pose(self):
        candidates = [('outside',.9,view(4)),('wrong',.89,view(0,4)),('ok',.84,view())]
        self.assertEqual(rerank(view(),candidates,None,objects=True),'outside')
        self.assertEqual(rerank(view(),candidates,pose(0),objects=False),'ok')
        self.assertEqual(rerank(view(),candidates,pose(0),objects=True),'ok')
        self.assertEqual(rerank(view(),candidates,pose(4),objects=False),'outside')

    def test_only_complete_candidates_can_be_opened(self):
        w = Wallet(True)
        w.seen.update([('anchor','geometry'),('anchor','context'),('raw','geometry')])
        h, service = Mock(), Mock()
        ranked = [('anchor',1.),('raw',.94),('left',.92),('right',.91)]
        self.assertEqual(challenge('G','anchor','raw',ranked,w,h,'q',service),'raw')
        h.predict.assert_not_called()
        service.features.assert_not_called()
        for k in ('left','right'):
            w.seen.update([(k,'geometry'),(k,'context')])
        h.predict.return_value = pose(0)
        service.features.side_effect = {'left':view(4),'right':view(),'q':view()}.__getitem__
        self.assertEqual(challenge('G','anchor','left',ranked,w,h,'q',service),'right')
        self.assertEqual(w.stats['swaps'],1)

    def test_object_support_is_an_independent_intervention(self):
        candidates = [('a',.91,view()),('b',.90,view())]
        with patch('collab_cached_layout30.consistency',side_effect=[0.,.6]) as score:
            self.assertEqual(rerank(view(),candidates,pose(0),objects=False),'a')
            score.assert_not_called()
            self.assertEqual(rerank(view(),candidates,pose(0),objects=True),'b')

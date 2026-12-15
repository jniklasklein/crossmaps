import unittest

import numpy as np

from terminal_active_replay import (
    compile_round, independent, insert, reuse_reply,
)
from terminal_cycle import Edge


class Directory:
    visits = [0,0,0,3,3,3]
    members = {0:[0,1,2],3:[3,4,5]}
    robots = ['rover_a']*3+['rover_b']*3


def fixture(pairs):
    edges = [Edge(1,0,tuple(ids),np.eye(4)) for ids,_ in pairs]
    records = [(ids,np.eye(4),flags) for ids,flags in pairs]
    return edges,records


class TestArchive(unittest.TestCase):
    def test_returned_older_frame_does_not_break_receipt_order(self):
        order = {(5,1):0,(5,0):1}
        self.assertEqual(list(insert(order,(3,1))), [(3,1),(5,1),(5,0)])
        self.assertEqual(list(insert(order,(5,2))), [(5,1),(5,0),(5,2)])
        for p in [(5,1),(0,5),(2,2)]:
            with self.assertRaises(ValueError):
                insert(order,p)

    def test_distinct_captures_not_same_target(self):
        edges,_ = fixture([((3,1,4,1),[]), ((3,0,5,1),[])])
        self.assertFalse(independent(edges[0],Directory.visits))
        self.assertTrue(independent(edges[1],Directory.visits))
        self.assertFalse(independent(edges[1],[0,1,1,3,3,3]))

    def test_reuse_one_remote_image_across_local_views(self):
        edges,records = fixture([((3,0,5,1),[])])
        args = Directory(),set(range(6)),{(3,0):0},edges,records,(0,1),(3,0),(4,1)
        self.assertEqual(reuse_reply(*args,False),(None,1))
        self.assertEqual(reuse_reply(*args,True),(0,3))

    def test_extra_conflict_blocks_rechecks_without_losing_initial_order(self):
        edges,records = fixture([((3,0,4,1),[]),((3,0,5,1),['scene'])])
        order = {(3,0):0}
        args = Directory(),set(range(6)),order,edges,records,(0,1),(3,0),(4,1)
        self.assertEqual(reuse_reply(*args,False),(0,1))
        self.assertEqual(reuse_reply(*args,True),(None,3))
        self.assertEqual(order,{(3,0):0})

    def test_unseen_failure_cannot_change_encounter(self):
        edges,records = fixture([((3,0,4,1),[]),((3,0,5,1),['depth'])])
        order = {(3,0):0,(4,1):1}
        self.assertEqual(compile_round(records,edges,order,Directory.visits),(set(),{0}))
        self.assertEqual(compile_round(records,edges,insert(order,(5,1)),Directory.visits),
                         ({(0,3)},set()))


if __name__ == '__main__':
    unittest.main()

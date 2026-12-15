import unittest

from terminal_clique import decide, distinct, locations, solve
from terminal_cycle import triangles
from test_terminal_cycle import fleet, pose
from collab_context_history import RADIUS_M


def setup():
    edges = fleet(4)
    robots = list('abcd')
    frames = [{} for _ in range(24)]
    for i,edge in enumerate(edges):
        for j,k in enumerate(edge.frames):
            r = edge.source if j%2==0 else edge.target
            frames[k] = dict(robot_id=robots[r],T_local_camera=pose(i*8.))
    return edges,robots,frames


class CliqueTests(unittest.TestCase):
    def test_exact_join_and_complete_membership(self):
        for copies in range(1,4):
            edges = fleet(4)*copies
            count,members = solve(edges,triangles(edges))
            self.assertEqual(count,copies**6)
            self.assertEqual(members,set(range(6*copies)))

    def test_all_triangles_present_but_not_jointly_realizable(self):
        edges = fleet(4)*2
        # AB=0 AC=1 AD=2 BC=3 BD=4 CD=5. The ACD triangle
        # wants another CD certificate than the BCD triangle.
        triples = [(0,3,1),(0,4,2),(1,11,2),(3,5,4)]
        self.assertEqual(solve(edges,triples),(0,set()))
        triples.append((1,5,2))
        self.assertEqual(solve(edges,triples),(1,set(range(6))))

    def test_separation_uses_only_camera_distance_on_common_robot(self):
        edges,robots,frames = setup()
        before = decide(edges,frames,robots)
        self.assertEqual(before['separated']['assignments'],1)
        for f in frames:
            f['T_local_camera'] = pose()
        after = decide(edges,frames,robots)
        self.assertEqual(after['separated']['assignments'],0)
        self.assertEqual(after['disjoint']['assignments'],1)
        self.assertEqual(after['clique']['assignments'],1)

    def test_strict_separation_tests_all_distances(self):
        for x,expected in [(RADIUS_M,True),(RADIUS_M-.01,False)]:
            first = {0:pose()[:2,:3]*0,1:None}
            second = {0:first[0].copy(),2:None}
            second[0][:,0] = [x,2*x]
            self.assertEqual(distinct(first,second),expected)

    def test_reject_wrong_camera_owner(self):
        edges,robots,frames = setup()
        frames[0]['robot_id']='c'
        with self.assertRaises(ValueError):
            locations(edges[0],frames,robots)

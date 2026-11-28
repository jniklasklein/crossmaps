from types import SimpleNamespace
import unittest

from probes.prefix_probe import prefix_view


class PrefixTests(unittest.TestCase):
    def test_excludes_either_endpoint_at_or_after_cut_and_strips_future_local_poses(self):
        frames={i:{'stamp_ns':t} for i,t in enumerate([0,9,10,11])}
        edges={n:dict(kind='loop',source_frame=a,target_frame=b)
               for n,(a,b) in enumerate([(0,1),(1,2),(2,1),(0,3),(3,2)])}
        edges[8]=dict(kind='odometry')
        b=SimpleNamespace(keyframes=frames,constraints=edges)
        prefix=prefix_view(b,10)
        self.assertEqual(set(prefix.keyframes),{0,1})
        self.assertEqual(set(prefix.constraints),{0})
        self.assertEqual(len(b.keyframes),4)
        self.assertEqual(len(b.constraints),6)

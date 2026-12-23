"""Invariant tests for the E37 on-wire index and query policy."""
import unittest
import numpy as np
from signature37 import choose, encode, decode, rank, plan, ROW, BITS, BINS, REPS, DIM


def frame(owner, index, offset=0, empty=False):
    rng=np.random.default_rng(index)
    rows=[dict(entity_id="chair" if j<2 else "table",quality=.9,local_id=j,
               dino=rng.normal(size=384),points_camera=np.tile([j+offset,0,2],(30,1)))
          for j in range(3)]
    return dict(id=f"{owner}-{index}",robot_id=owner,source_id=owner+"-1",
                feature_space_id="test",global_descriptor=rng.normal(size=384),
                surfaces=[] if empty else rows,arrival_s=index)


class TestDirection(unittest.TestCase):
    def test_refetch_uses_receiver_lru(self):
        from signature_cache37 import bill
        owners = {"q":"a", "t":"b", "u":"c"}
        sizes = {"t":120, "u":300}
        queries = [("q","b",["t"]),("q","c",["u"]),("q","b",["t"])]
        unlimited = bill(queries, owners, sizes, None)
        limited = bill(queries, owners, sizes, 1)
        self.assertEqual((unlimited["downloads"],unlimited["peak"]), (2,420))
        self.assertEqual((limited["downloads"],limited["peak"]), (3,300))
        self.assertGreater(limited["geometry"],unlimited["geometry"]+120)

    def test_paid_per_robot(self):
        from signature_score37 import audit
        data={f["id"]:f for f in [frame(a,i) for a in "abc" for i in range(3)]}
        queries=[["a-1","b",["b-0","b-1"]],["a-2","b",["b-1"]],["c-2","b",["b-1"]]]
        expected=[(q,b) for q,b,_ in queries]
        pred=dict(queries=queries,wire={"directory":2},bytes=2,rows=[["a-1","b-0",None]])
        self.assertEqual(audit(pred,expected,data),[2,1])
        for bad in (dict(rows=[["a-2","b-2",None]]),dict(bytes=3),dict(queries=queries[:-1])):
            with self.assertRaises(ValueError): audit({**pred,**bad},expected,data)
        for ts in (["b-2"],["b-0","b-0"],["c-0"],["b-0","b-1","b-2"]):
            queries[0][2]=ts
            with self.assertRaises(ValueError): audit(pred,expected,data)

    def test_packets(self):
        full,sk,doc,q=encode(frame("a",0))
        self.assertEqual(len(sk),2+3*32)
        self.assertEqual(ROW.itemsize,32)
        self.assertEqual(len(doc),4+REPS*BINS*DIM)
        self.assertEqual(q.size,REPS*BINS*DIM)
        self.assertLess(len(sk),len(full))
        vectors,xyz,qual,owners=decode(sk)
        np.testing.assert_array_equal(owners,[0,0,1])
        np.testing.assert_array_equal(xyz,[[0,0,2],[1,0,2],[2,0,2]])
        self.assertEqual(vectors.shape,(3,BITS))
        with self.assertRaises(ValueError): decode(sk[:-1])
        with self.assertRaises(ValueError): decode(sk+b"x")

    def test_direction_preserved(self):
        f=frame("a",0)
        x=encode(f)
        for obj in f["surfaces"]:obj["dino"]*=2
        y=encode(f)
        self.assertEqual(x[1:3],y[1:3])
        v=decode(x[1])
        for order in rank(v,{"same":v}).values(): self.assertEqual(order,["same"])

    def test_spatial_penalty_breaks_tie(self):
        v=decode(encode(frame("a",0))[1])
        points=v[1].copy()
        points[2]+=4
        r=rank(v,{"a":(v[0],points,*v[2:]),"b":v})
        self.assertEqual(r["rare"],["a","b"])
        self.assertEqual(r["spatial"],["b","a"])

    def test_empty(self):
        v=decode(encode(frame("a",0,empty=True))[1])
        self.assertFalse(any(rank(v,{"a":v}).values()))
        plans,*_=plan([frame(a,0,empty=True) for a in "ab"])
        for arm,(orders,_) in plans.items():
            if arm!="image_cache": self.assertFalse(any(orders.values()))

    def test_cache(self):
        self.assertEqual(choose(["a","b","c"],{"a","c"}),["a","c"])
        self.assertEqual(choose(["a","b"],{"a"}),["a","b"])
        self.assertEqual(choose([],set()),[])

    def test_prefix_and_refinement_cost(self):
        fs=[frame(a,i) for i in range(3) for a in "abc"]
        first,costs,_,_=plan(fs[:6])
        later,_,_,_=plan(fs)
        for arm,(orders,_) in first.items():
            for pair,targets in orders.items():
                self.assertEqual(later[arm][0][pair],targets)
                self.assertLessEqual(len(targets),2)
                self.assertEqual(len(targets),len(set(targets)))
                self.assertIn(pair[1]+pair[0][1:],targets)
        self.assertGreater(costs["detail"],sum(len(encode(f)[0])*2 for f in fs[:6]))
        self.assertGreater(costs["requests"],0)
        fs[-1]["feature_space_id"]="bad"
        with self.assertRaises(ValueError): plan(fs)

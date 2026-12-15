"""Synthetic controls for multi-view object packets and independent decisions."""
from copy import deepcopy
import unittest
from unittest.mock import patch
import zlib

import numpy as np

from mv_directory import directory
from mv_objects import BASELINE, Patch, build, decode, encode, match, overlap, windows
from mv_replay import cache_key, score
from mv_verify import REPLY, adaptive, association, decide, local, measure, permits


def shift(x):
    transform = np.eye(4)
    transform[0, 3] = x
    return transform


def frame(robot, n, x=0., feature=0):
    d = np.zeros(384, np.float32)
    d[feature] = 1.
    points = np.array([[i*.08-x, j*.08, 2.] for i in range(3) for j in range(4)])
    return dict(id=f'{robot}-{n}', robot_id=robot, source_id=robot+'-session',
                stamp_ns=n, T_local_camera=shift(x), global_descriptor=d,
                K=np.array([[80., 0, 64.], [0, 80., 48.], [0, 0, 1.]]),
                rgb=np.full((96, 128, 3), 110, np.uint8),
                depth=np.full((96, 128), 2., np.float32),
                surfaces=[dict(points_camera=points, dino=d),
                          dict(points_camera=points+[.8, 0, 0], dino=d)])


def pair(robot, x=.4):
    return build(frame(robot, 0), frame(robot, 1, x), shift(-x))


class TestObjectTracks(unittest.TestCase):
    def test_return_after_many_moving_views(self):
        x = [0.,0.,.2,.4,.7,.9,1.3,1.,.6,.6]
        frames = [frame('a',i,p) for i,p in enumerate(x)]
        early, late, _ = list(windows(frames,stops=True))[0]
        self.assertEqual((early['stamp_ns'],late['stamp_ns']),(1,9))
        self.assertNotIn((1,9),[(u['stamp_ns'],v['stamp_ns']) for u,v,_ in windows(frames)])
        with patch('mv_verify.refit',return_value=shift(-.6)):
            self.assertEqual(adaptive(frames)[1],'settled')
            self.assertEqual(adaptive(frames[1:-1])[1],'recent')
        with patch('mv_verify.refit',return_value=None):
            self.assertEqual(adaptive(frames),([], 'recent'))

    def test_symmetric_partial_coverage(self):
        points = np.arange(60).reshape(-1, 3).astype(float)
        partial = points[:5]
        for a,b in [(points,partial),(partial,points)]:
            self.assertAlmostEqual(overlap(a,b),.5)
        self.assertEqual(overlap(points,points+1),0.)

    def test_one_to_one_matches_require_descriptor_and_intersection(self):
        a,b = sorted(pair('a').tracks,key=lambda t:t.points[:,0].mean())
        other = Patch(np.roll(a.descriptor,1),a.points)
        self.assertFalse(list(match([a],[b,other],np.eye(4))))
        links = list(match([a,a],[a],np.eye(4)))
        self.assertEqual(len(links),1)
        self.assertEqual(len(list(match([a],[b],shift(.8)))),1)

    def test_refit_groups_repeated_parts_not_neighbors(self):
        a,b = pair('a'),pair('b')
        self.assertEqual([p.counts for p in a.tracks],[2,2])
        result = association(a,b,np.eye(4))
        self.assertEqual((result['matches'],result['stable']),(2,2))
        self.assertAlmostEqual(result['spread_m'],.8,places=5)
        for t in b.tracks:
            t.counts = 1
        self.assertEqual(association(a,b,np.eye(4))['stable'],0)

    def test_singletons_preserved_and_invalid_measurements_ignored(self):
        x,y = frame('a',0),frame('a',1,.4)
        y['surfaces'][0]['recognition_only'] = True
        x['surfaces'][1]['points_camera'][:] = np.nan
        self.assertEqual([t.counts for t in build(x,y,shift(-.4)).tracks],[1,1])
        y['source_id'] = 'another-session'
        with self.assertRaises(ValueError):
            build(x,y,shift(-.4))

    def test_distinct_exposures_and_order(self):
        frames = [frame('a',i,x) for i,x in enumerate([0.,.01,.5,3.])]
        [(first,last,step)] = list(windows(frames[::-1]))
        self.assertEqual((first['stamp_ns'],last['stamp_ns']),(1,2))
        np.testing.assert_allclose(step,shift(-.49))
        with self.assertRaises(ValueError):
            list(windows(frames+[frames[0]]))

    def test_only_measured_baseline_qualifies(self):
        frames = [frame('a',0),frame('a',1,.3)]
        with patch('mv_verify.refit',side_effect=[None,shift(-BASELINE+.001),shift(-BASELINE)]):
            self.assertFalse(local(frames))
            self.assertFalse(local(frames))
            self.assertEqual(len(local(frames)),1)

    def test_packet_round_trip_and_clipping(self):
        original = pair('a')
        original.frames[0]['depth'][0,:5] = [np.nan,-1.,8.001,8.,2.0121]
        data = encode(original)
        restored = decode(data)
        np.testing.assert_allclose(restored.step,original.step)
        for old,new in zip(original.frames,restored.frames):
            self.assertEqual(new['id'],old['id'])
            self.assertEqual(new['rgb'].shape,old['rgb'].shape)
            self.assertNotIn('T_local_camera',new)
            self.assertNotIn('surfaces',new)
            np.testing.assert_allclose(new['K'],old['K'])
        np.testing.assert_allclose(restored.frames[0]['depth'][0,:5],[0.,0.,0.,8.,2.012])
        self.assertEqual(len(restored.tracks),2)
        for a,b in zip(restored.tracks,original.tracks):
            self.assertEqual(a.counts,b.counts)
            np.testing.assert_allclose(a.descriptor,b.descriptor)
            np.testing.assert_allclose(a.points,b.points,atol=1.e-6)
        with self.assertRaises(ValueError):
            decode(zlib.compress(zlib.decompress(data)[:-1]))

    def test_cache_depends_on_content_not_just_capture_ids(self):
        views = pair('a').frames
        old = cache_key(views)
        self.assertEqual(cache_key(deepcopy(views)),old)
        self.assertNotEqual(cache_key(views[::-1]),old)
        for field in ('K','rgb','depth','T_local_camera','points_camera','dino'):
            other = deepcopy(views)
            source = other[0] if field in other[0] else other[0]['surfaces'][0]
            source[field].flat[0] += 1
            self.assertNotEqual(cache_key(other),old,field)


class TestSubmapVerification(unittest.TestCase):
    def test_transform_chain_evaluated_at_latest_anchors(self):
        left,right = pair('a'),pair('b',.5)
        def fit(i,j):
            # Express a fixed inter-anchor pose in each early/late pair.
            source = left.step if i=='a-0' else np.eye(4)
            target = right.step if j=='b-0' else np.eye(4)
            return np.linalg.inv(target) @ source
        record = measure(left,right,fit)
        self.assertEqual(record['fits'],4)
        np.testing.assert_allclose(record['residual'],[0.,0.],atol=1.e-7)
        self.assertTrue(permits(record)['graph'])
        record = measure(left,right,lambda i,j: shift(.6) if i+j=='a-0b-0' else fit(i,j))
        self.assertFalse(record['consistent'])
        self.assertFalse(any(permits(record).values()))

    def test_no_inferred_link_without_latest_pair(self):
        self.assertIsNone(measure(pair('a'),pair('b'),
                                  lambda i,j: None if i+j=='a-1b-1' else np.eye(4)))

    def test_gates_not_interchangeable(self):
        row = dict(fits=3,consistent=True,veto=False,stable=1,spread_m=.5,photo=.85)
        self.assertTrue(all(permits(row).values()))
        for change in (dict(fits=2),dict(veto=True),dict(consistent=False)):
            self.assertFalse(any(permits(dict(row,**change)).values()))
        self.assertFalse(permits(dict(row,stable=0))['tracked'])
        self.assertFalse(permits(dict(row,photo=.84))['photo'])
        self.assertFalse(permits(dict(row,spread_m=.49))['graph'])

    def test_failed_checks_still_cost_payload_and_reply(self):
        left,right = pair('a'),pair('b')
        cap = len(encode(left))+4+REPLY
        with patch('mv_verify.refit',return_value=None) as verify:
            result = decide([left],[right],cap-1)
            self.assertEqual((result['bytes'],result['attempts']),(0,0))
            verify.assert_not_called()
            result = decide([left],[right],cap)
            self.assertEqual((result['packets'],result['bytes']),(1,cap))
            self.assertFalse(result['records'])
            self.assertEqual(verify.call_count,1)
            self.assertNotIn('T_local_camera',verify.call_args.args[0])

    def test_grading_only_latest_anchor_and_unknowns(self):
        ref = {'a1':shift(1.),'b1':shift(3.)}
        record = dict(ids=[['a0','a1'],['b0','b1']],T=shift(-2.).tolist())
        result = dict(records=[record])
        score(result,ref)
        self.assertEqual(record['outcome'],'correct')
        record['T'] = shift(2.).tolist()
        score(result,ref)
        self.assertEqual(record['outcome'],'wrong')
        score(result,dict(ref,b1=None))
        self.assertEqual(record['outcome'],'unscored')

    def test_directory_tie_not_unique_and_no_third_agent(self):
        a,b = frame('a',0),frame('b',0)
        data = dict(pair=[a,b])
        self.assertFalse(directory(data)['pair']['dino']['unique'])
        data['rival'] = [a,frame('b',1)]
        row = directory(data)['pair']
        self.assertEqual(row['others'],1)
        self.assertFalse(row['material']['unique'])
        self.assertFalse(row['dino']['unique'])
        data['rival'] = [a,frame('b',1,feature=1)]
        row = directory(data)['pair']
        self.assertTrue(row['dino']['unique'])
        self.assertTrue(row['material']['unique'])
        self.assertEqual(row['bytes'],3*(384*2+144+8))
        data['unrelated'] = [frame('c',0),frame('d',0)]
        self.assertEqual(directory(data)['pair'],row)

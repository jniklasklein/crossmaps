import json
import unittest

import numpy as np

from collab_retrieval_exchange import (
    _compact_summary, _encode_evidence, _decode_evidence, replay_exchange,
)


def frame(fid, seconds, seed=7):
    robot = fid[0]
    rng = np.random.default_rng(seed)
    points = rng.uniform(.1, 1, (30, 3))
    return dict(id=fid, robot_id=robot, source_id=robot+'-one', session_id='one',
                stamp_ns=int(seconds*1e9), arrival_s=seconds, feature_space_id='native',
                global_descriptor=np.array([1., .2]), K=np.eye(3), T_local_camera=np.eye(4),
                rgb=rng.integers(0, 256, (40, 60, 3), dtype=np.uint8),
                depth=rng.random((40, 60), dtype=np.float32),
                surfaces=[dict(entity_id='e1', local_id='1', points_camera=points,
                               quality=1., dino=np.array([1., 0.]))])


class ExchangeTests(unittest.TestCase):
    def test_lossless_no_truth_or_masks_in_evidence(self):
        source = frame('A0', 0)
        source['depth'][0, 0] = np.nan
        data = _encode_evidence(source)
        self.assertEqual(data, _encode_evidence(dict(source, gt='secret', surfaces=[])))
        decoded = _decode_evidence(data)
        for field in ('K', 'rgb', 'depth', 'T_local_camera'):
            self.assertEqual(source[field].dtype, decoded[field].dtype)
            self.assertEqual(source[field].tobytes(), decoded[field].tobytes())
        self.assertNotIn('surfaces', decoded)
        self.assertEqual(decoded['id'], 'A0')

    def test_wire_totals_cold_start_and_cache(self):
        frames = [frame('A0', 0), frame('B0', 1), frame('B1', 2)]
        result = replay_exchange(frames, 'global')
        self.assertEqual([x['basis'] for x in result['checks']], ['fetched', 'cache'])
        self.assertEqual(result['delivered'], dict(summary=3, request=1, evidence=1, report=2))
        self.assertEqual(result['wire_bytes'], sum(result['bytes_by_kind'].values()))
        self.assertEqual(result['wire_bytes'], sum(result['bytes_by_sender'].values()))
        self.assertGreater(result['bytes_by_kind']['evidence'], len(_encode_evidence(frames[0])))
        self.assertEqual(json.loads(json.dumps(result)), json.loads(json.dumps(
            replay_exchange(frames, 'global'))))

    def test_global_voting_feature_space_and_budget(self):
        frames = [frame('A0', 0), frame('A1', 1), frame('B0', 2)]
        frames[0]['global_descriptor'] = [0, 1]
        self.assertEqual(replay_exchange(frames, 'global', budget=1)['queries'][-1]['targets'], ['A1'])
        self.assertEqual(replay_exchange(frames, 'global', budget=0)['checks'], [])
        frames[-1]['feature_space_id'] = 'other'
        self.assertEqual(replay_exchange(frames, 'global')['checks'], [])

    def test_object_modes_consume_only_delivered_packets(self):
        frames = [frame('A0', 0), frame('B0', .01)]
        for mode in ('segments', 'objects', 'graph', 'compact'):
            with self.subTest(mode=mode):
                result = replay_exchange(frames, mode)
                self.assertEqual(result['queries'][-1]['targets'], ['A0'])
                delayed = replay_exchange(frames, mode, bps=1000)
                self.assertEqual(delayed['checks'], [])
                self.assertEqual(delayed['delivered'], dict(summary=2))

    def test_compact_is_a_deterministic_wire_only_graph_ablation(self):
        from collab_object_retrieval import _decode, _encode
        a = frame('A0', 0)
        rng = np.random.default_rng(42)
        a['surfaces'] = [dict(a['surfaces'][0], entity_id=str(i), quality=.5 + .05*i,
                              dino=rng.normal(size=384), clip=rng.normal(size=512))
                         for i in range(10)]
        original = _encode(a)
        packed = _compact_summary(a)
        self.assertEqual(packed, _compact_summary(dict(a, truth='hidden')))
        self.assertEqual(original, _encode(a))
        self.assertLess(len(packed), len(original))
        source, key, space, rows = _decode(packed)
        self.assertEqual((source, key), (('A', 'A-one'), 'A0'))
        self.assertNotEqual(space, a['feature_space_id'])
        self.assertEqual(len(rows), 8)
        for row, full in zip(rows, _decode(original)[3]):
            self.assertEqual((row.track, row.quality), (full.track, full.quality))
            np.testing.assert_array_equal(row.center, full.center)
            self.assertEqual((row.dino.size, row.clip.size), (96, 32))
        frames = [a, dict(frame('B0', 1), surfaces=a['surfaces'])]
        full = replay_exchange(frames, 'graph')
        small = replay_exchange(frames, 'compact')
        self.assertEqual(len(small['checks']), 1)
        self.assertEqual(full['checks'], small['checks'])
        self.assertLess(small['bytes_by_kind']['summary'], full['bytes_by_kind']['summary'])
        self.assertEqual(small['bytes_by_kind']['evidence'], full['bytes_by_kind']['evidence'])

    def test_inflight_deduplication(self):
        frames = [frame('A0', 0), frame('B0', 1), frame('B1', 1.1)]
        result = replay_exchange(frames, 'global', bps=8000)
        self.assertEqual(result['delivered']['request'], 1)
        self.assertEqual([x['basis'] for x in result['checks']], ['fetched', 'coalesced'])
        self.assertEqual(result['checks'][0]['time_s'], result['checks'][1]['time_s'])
        self.assertGreater(result['checks'][0]['time_s'], 1.1)

    def test_selective_requests_and_window(self):
        frames = [frame(k, i) for i,k in enumerate(('A0','A1','A2','B0','B1','B2'))]
        for i,f in enumerate(frames):
            f['global_descriptor'] = np.eye(3)[i % 3]
        limited = replay_exchange(frames, 'global', admission='window', bps=8000)
        self.assertEqual(limited['delivered']['request'], 1)
        reciprocal = replay_exchange(frames,'global',admission='reciprocal')
        self.assertEqual([(c['source'],c['target']) for c in reciprocal['checks']],[('B2','A2')])
        self.assertEqual(reciprocal['delivered']['summary'],6)
        self.assertRaises(ValueError,replay_exchange,frames,'global',admission='future')

    def test_outage_and_partial_transfers(self):
        frames = [frame('A0', 0), frame('B0', 3)]
        original = replay_exchange(frames, 'global', bps=8000)
        interrupted = replay_exchange(frames, 'global', bps=8000, outages=[(.05, 2)])
        self.assertEqual(interrupted['fragment_retries'], 1)
        self.assertEqual(interrupted['wire_bytes'] - original['wire_bytes'], 50)
        self.assertEqual(interrupted['checks'], original['checks'])
        self.assertEqual(replay_exchange(frames, 'global', outages=[(0,4)])['checks'], [])
        late = replay_exchange(frames, 'global', bps=8000, deadline_s=4)
        self.assertEqual(late['missing_checks'], 1)
        self.assertGreater(late['bytes_by_kind']['evidence'], 0)
        self.assertEqual(late['checks'], [])
        self.assertLess(late['wire_bytes'], original['wire_bytes'])
        for cap in (0, 1, 1200, 2000):
            clipped = replay_exchange(frames, 'global', byte_cap=cap)
            self.assertLessEqual(clipped['wire_bytes'], cap)
            self.assertEqual(clipped['checks'], [])

    def test_invalid_cohorts_fail_closed(self):
        a = frame('A0', 0)
        b = frame('B0', 1)
        for frames in ([a], [b, a], [a, b, b], [a, dict(b, source_id=a['source_id'])],
                       [a, b, dict(frame('B1', 2), session_id='two')]):
            with self.assertRaises(ValueError):
                replay_exchange(frames, 'global')

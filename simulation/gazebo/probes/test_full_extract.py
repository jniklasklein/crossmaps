"""Full E17 extraction without ROS, model weights or network access."""
from hashlib import sha256
import json
from pathlib import Path
from struct import pack
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

import full_extract as fe
from test_kimera_stream import chunk, record, u32


T0 = 1_666_027_966_000_000_000


def bag_data():
    def head(offset):
        return fe.MAGIC + record(3, b' ', conn_count=u32(11), chunk_count=u32(1),
                                 index_pos=pack('<Q', offset))

    compressed = b''.join(chunk(1, declare=True))
    return (head(len(head(0)) + len(compressed)) + compressed
            + record(7, b'') * 11 + record(6, b''))


def msg(name, elapsed, body=b''):
    return name, name, pack('<III', 1, *divmod(T0 + elapsed, fe.NS)) + body


def deserialize(raw, key):
    if key in fe.INFO:
        return SimpleNamespace(
            header=SimpleNamespace(frame_id=fe.RIG + key.split('/')[0] + '_optical_frame'),
            height=480, width=640, D=np.zeros(5), K=np.eye(3).ravel())
    v = SimpleNamespace(x=1., y=0., z=0., w=1.)
    return SimpleNamespace(angular_velocity=v, linear_acceleration=v,
                           pose=SimpleNamespace(pose=SimpleNamespace(position=v, orientation=v)),
                           twist=SimpleNamespace(twist=SimpleNamespace(linear=v, angular=v)))


def sequence():
    # The first colour is unpaired. Late synchronized data supersedes a
    # later stamp in the same bin, and duplicates must never rewrite it.
    yield msg('imu', -3)
    yield msg('odom', -2)
    for k in fe.INFO:
        yield msg(k, 0)
    yield msg('rgb', 0)
    yield msg('z', 1)
    for t in (166_666_666, 20, 166_666_667, 500_000_000):
        yield msg('rgb', t)
        yield msg('z', t)
    yield msg('rgb', 20, b'bad copy')
    yield msg('odom', 4)
    yield msg('odom', 4)
    yield msg('imu', 1_000_000)
    yield msg('z', 10 * fe.NS)
    yield msg('rgb', 10 * fe.NS)
    yield msg('imu', 20 * fe.NS + 2)


class FullExtraction(unittest.TestCase):
    def setUp(self):
        d = tempfile.TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.root = Path(d.name)
        self.path = self.root / 'thoth.bag'
        self.folder = self.root / 'cache'
        store = SimpleNamespace(deserialize_ros1=deserialize)
        p = patch.object(fe, 'get_typestore', return_value=store)
        p.start()
        self.addCleanup(p.stop)

    def test_exact_bins_partial_tail_and_manifest(self):
        raw = bag_data()
        self.path.write_bytes(raw)

        def fake_records(bag, owner, workers):
            self.assertEqual(len(list(fe.chunks(bag, 1))), 1)
            yield from sequence()

        with patch.dict(fe.EXPECTED, thoth=(len(raw), T0, 1)), patch.object(fe, 'records', fake_records):
            fe.run(self.path, self.folder, stall=0)
            with self.assertRaises(FileExistsError):
                fe.run(self.path, self.folder, stall=0)
        manifest = json.loads((self.folder / 'manifest.json').read_text())
        self.assertEqual(manifest['bag_sha256'], sha256(raw).hexdigest())
        self.assertEqual(manifest['samples'], 4)
        self.assertEqual(manifest['paired'], 5)
        self.assertEqual(manifest['rgb_only'], 1)
        self.assertEqual(manifest['depth_only'], 1)
        self.assertEqual(manifest['files'], ['0000.npz', '0010.npz', '0020.npz'])
        self.assertEqual(manifest['missing_bins'], [2] + list(range(4, 60)))
        self.assertEqual(manifest['streams']['odom']['duplicates'], 1)
        self.assertEqual(manifest['streams']['rgb']['duplicates'], 1)
        self.assertEqual(manifest['streams']['imu']['max_gap_ns'], 19_999_000_002)
        for b in manifest['blocks']:
            digest = sha256((self.folder / b['file']).read_bytes()).hexdigest()
            self.assertEqual(b['sha256'], digest)
        with np.load(self.folder / '0000.npz') as data:
            np.testing.assert_array_equal(data['stamps'] - T0, [20, 166_666_667, 500_000_000])
            self.assertEqual(data['0_rgb'].tobytes(), msg('rgb', 20)[2])
            self.assertEqual(data['odom'].shape, (2, 10))
        with np.load(self.folder / '0020.npz') as data:
            self.assertEqual(data['odom'].shape, (0, 10))
            self.assertEqual(data['imu'].shape, (1, 7))
            self.assertEqual(data['stamps'].shape, (0,))

    def test_wrong_owner_and_corrupt_directory(self):
        raw = bag_data()
        self.path.write_bytes(raw)
        with patch.dict(fe.EXPECTED, thoth=(len(raw), T0, 1)):
            with self.assertRaisesRegex(ValueError, 'Wrong bag owner'):
                fe.run(self.path, self.folder, stall=0)
        self.assertFalse((self.folder / 'manifest.json').exists())
        self.path.write_bytes(raw[:-len(record(6, b''))] + record(7, b''))
        with self.path.open('rb') as f, self.assertRaisesRegex(ValueError, 'directory'):
            list(fe.chunks(fe.GrowingBag(self.path, f, len(raw), 0), 1))

    def test_resume_replays_diagnostics_without_rewriting_or_duplicating_blocks(self):
        self.folder.mkdir()
        fe.extract(sequence(), self.folder, 'thoth', T0)
        original = self.folder / '0000.npz'
        before = original.stat().st_ino, original.stat().st_mtime_ns
        extended = [*sequence(), msg('rgb', 30 * fe.NS), msg('z', 30 * fe.NS)]
        resumed = fe.extract(extended, self.folder, 'thoth', T0, resume=True)
        self.assertEqual(before, (original.stat().st_ino, original.stat().st_mtime_ns))
        self.assertEqual(resumed['files'], ['0000.npz', '0010.npz', '0020.npz', '0030.npz'])
        self.assertEqual(resumed['samples'], 5)
        self.assertEqual(resumed['streams']['odom']['duplicates'], 1)
        self.assertEqual(resumed['streams']['rgb']['duplicates'], 1)

    def test_resume_rejects_mismatched_images_or_sealed_manifest(self):
        self.folder.mkdir()
        fe.extract(sequence(), self.folder, 'thoth', T0)
        changed = [(key, ty, raw + b'other') for key, ty, raw in sequence()]
        with self.assertRaisesRegex(ValueError, 'inconsistent block'):
            fe.extract(changed, self.folder, 'thoth', T0, resume=True)
        self.path.write_bytes(bag_data())
        (self.folder / 'manifest.json').write_text('{}')
        with self.assertRaisesRegex(FileExistsError, 'already sealed'):
            fe.run(self.path, self.folder, resume=True)

    def test_wait_for_append_and_abort_stall(self):
        self.path.write_bytes(b'abc')
        with self.path.open('rb') as f:
            bag = fe.GrowingBag(self.path, f, 6, 1)
            def append(_):
                with self.path.open('ab') as out:
                    out.write(b'def')
            with patch.object(fe.time, 'sleep', side_effect=append):
                self.assertEqual(bag.read(6), b'abcdef')
        with self.path.open('rb') as f:
            with self.assertRaises(TimeoutError):
                fe.GrowingBag(self.path, f, 7, 0).read(7)
            with self.assertRaises(ValueError):
                fe.GrowingBag(self.path, f, 5, 0)

    def test_reject_wrong_drive_and_late_clock(self):
        self.folder.mkdir()
        with self.assertRaisesRegex(ValueError, 'Unexpected first'):
            fe.extract(sequence(), self.folder, 'thoth', T0 + 1)
        events = [*sequence(), msg('rgb', 30)]
        with self.assertRaisesRegex(ValueError, 'reorder allowance'):
            fe.extract(iter(events), self.folder, 'thoth', T0)

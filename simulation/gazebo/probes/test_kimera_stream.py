"""In-memory ROS1 records, independent of optional ROS and dataset files."""
import bz2
from io import BytesIO
from struct import pack
import unittest
from unittest.mock import patch

import kimera_stream as stream


def u32(n):
    return pack('<I', n)


def block(data):
    return u32(len(data)) + data


def fields(**kwargs):
    return b''.join(block(name.encode() + b'=' + val) for name, val in kwargs.items())


def record(op, body, **kwargs):
    return block(fields(op=bytes([op]), **kwargs)) + block(body)


def chunk(t, declare=False):
    stamp = pack('<II', 1_666_027_966, t)
    conn = u32(4)
    payload = b''
    if declare:
        payload += record(7, fields(type=b'sensor_msgs/Image'), conn=conn, topic=b'/camera')
    offset = len(payload)
    payload += record(2, b'rgb=' + u32(t), conn=conn, time=stamp)
    return (record(5, bz2.compress(payload), compression=b'bz2', size=u32(len(payload))),
            record(4, stamp + u32(offset), conn=conn, count=u32(1), ver=u32(1)))


HEADER = stream.MAGIC + record(3, b' ', conn_count=u32(1))
INITIAL = HEADER + b''.join(chunk(1, declare=True))
EPOCH = 1_666_027_966_000_000_000


def read(data, *args, **kwargs):
    with patch.object(stream.Path, 'open', return_value=BytesIO(data)):
        return list(stream.records('prefix.bag', *args, **kwargs))


class KimeraStreaming(unittest.TestCase):
    def test_complete_chunks_and_partial_tail(self):
        body, index = chunk(2)
        first = ('/camera', EPOCH + 1, 'sensor_msgs/msg/Image', b'rgb=' + u32(1))
        second = ('/camera', EPOCH + 2, 'sensor_msgs/msg/Image', b'rgb=' + u32(2))
        for workers in (1, 2):
            self.assertEqual(read(INITIAL + body[:-1], workers=workers), [first])
            self.assertEqual(read(INITIAL + body + index[:-2], workers=workers), [first, second])
            directory = record(7, fields(type=b'sensor_msgs/Image'), conn=u32(4), topic=b'/camera')
            self.assertEqual(read(INITIAL + body + index + directory, workers=workers),
                             [first, second])

    def test_filter_preserves_connection_and_skips_unneeded_decompression(self):
        data = INITIAL + b''.join(chunk(2) + chunk(3) + chunk(4) + chunk(5))
        with patch.object(stream, '_decode', wraps=stream._decode) as decode:
            result = read(data, EPOCH + 3, EPOCH + 4)
            self.assertEqual([x[1] for x in result], [EPOCH + 3])
            # First connection declaration, relevant chunk, unsealed final index.
            self.assertEqual(decode.call_count, 3)

    def test_unsupported_and_corrupt_chunks_fail_closed(self):
        with self.assertRaises(ValueError):
            read(b'not a bag')
        with self.assertRaises(ValueError):
            read(INITIAL.replace(b'compression=bz2', b'compression=lz4'))
        with self.assertRaises((OSError, ValueError)):
            read(INITIAL.replace(b'BZh', b'bad'))
        with self.assertRaises(ValueError):
            read(HEADER + u32(2**32 - 1))


if __name__ == '__main__':
    unittest.main()

"""ROS1 bz2 reader for the complete chunks of a partial Kimera-Multi bag.

The public bags keep their connection records inside chunks. No final bag
directory is needed; per-connection indices *following* chunks allow skipping
unwanted intervals before decompression. Bag time is NOT sensor header time.
"""
import bz2
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from struct import iter_unpack, unpack

MAGIC = b'#ROSBAG V2.0\n'
LIMIT = 64 << 20


def _uint(buf):
    return unpack('<I', buf)[0]


def _read(stream, n):
    if n > LIMIT:
        raise ValueError('Oversized Kimera record')
    buf = stream.read(n)
    if len(buf) != n:
        raise EOFError
    return buf


def _block(stream):
    return _read(stream, _uint(_read(stream, 4)))


def _fields(buf):
    f = BytesIO(buf)
    out = {}
    while f.tell() < len(buf):
        key, value = _block(f).split(b'=', 1)
        out[key.decode()] = value
    return out


def _stamp(sec, nsec):
    if nsec >= 1_000_000_000:
        raise ValueError('Bad nanoseconds')
    return sec * 1_000_000_000 + nsec


def _chunks(f, start, end):
    if f.read(len(MAGIC)) != MAGIC or _fields(_block(f))['op'] != b'\x03':
        raise ValueError('Expected ROS1 bag v2')
    _block(f)
    current = None
    seen = set()
    needed = False
    while True:
        try:
            header = _block(f)
        except EOFError:
            break
        h = _fields(header)
        op = h['op'][0]
        if op in (5, 7, 6):
            if current and needed:
                yield current
            current = None
            if op != 5:
                return  # Final directory
        try:
            raw = _block(f)
        except EOFError:
            break
        if op == 5:
            if h['compression'] != b'bz2':
                raise ValueError('Expected bz2 chunks')
            current = raw, _uint(h['size'])
            needed = False
        elif op == 4 and current:
            conn = _uint(h['conn'])
            if len(raw) != 12 * _uint(h['count']):
                raise ValueError('Invalid ROS1 chunk index')
            # First occurrence also declares this connection's message type.
            if conn not in seen or any(start <= _stamp(s, ns) < end
                                       for s, ns, offset in iter_unpack('<III', raw)):
                needed = True
            seen.add(conn)
        else:
            raise ValueError('Unexpected ROS1 record')
    if current:
        yield current  # Partial tail index: decode rather than risk missing data.


def _decode(pair):
    raw, n = pair
    if n > LIMIT:
        raise ValueError('Oversized chunk')
    decoder = bz2.BZ2Decompressor()
    buf = decoder.decompress(raw, max_length=n + 1)
    if len(buf) != n or not decoder.eof or decoder.unused_data:
        raise ValueError('Invalid compressed chunk')
    return buf


def _decoded(chunks, workers):
    if workers == 1:
        yield from map(_decode, chunks)
        return
    with ThreadPoolExecutor(max_workers=workers) as pool:
        queue = deque()
        for pair in chunks:
            queue.append(pool.submit(_decode, pair))
            if len(queue) >= 2 * workers:
                yield queue.popleft().result()
        for item in queue:
            yield item.result()


def records(path, start_ns=None, end_ns=None, workers=2):
    """Yield (topic, record_ns, normalized type, bytes) in bag order, [start,end)."""
    start = 0 if start_ns is None else start_ns
    end = 2**63 if end_ns is None else end_ns
    connections = {}
    with Path(path).open('rb') as f:
        for buf in _decoded(_chunks(f, start, end), workers):
            g = BytesIO(buf)
            while g.tell() < len(buf):
                h = _fields(_block(g))
                raw = _block(g)
                conn = _uint(h['conn'])
                if h['op'] == b'\x07':
                    package, kind = _fields(raw)['type'].decode().split('/')
                    connections[conn] = h['topic'].decode(), f'{package}/msg/{kind}'
                elif h['op'] == b'\x02':
                    stamp = _stamp(*unpack('<II', h['time']))
                    if start <= stamp < end:
                        topic, kind = connections[conn]
                        yield topic, stamp, kind, raw
                else:
                    raise ValueError('Unexpected record in chunk')

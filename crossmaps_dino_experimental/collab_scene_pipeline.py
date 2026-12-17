"""Object-guided alignment: one causal shortlist, one verifier, one set of gates.

The five policies are nested interventions, not five pipelines. A publisher
only exposes its own immutable local track IDs. No common ID, world pose,
labels, later views or global map solution enters nomination or verification.
"""
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import struct
import zlib

import cv2
import numpy as np

from collab_object_retrieval import ObjectIndex, _encode
from collab_retrieval_exchange import _GlobalIndex
from collab_scene_context import _nodes, assess


@dataclass(frozen=True)
class Policy:
    rank: str
    context: bool = False
    staged: bool = False


ARMS = {
    'A': Policy('global'),
    'B': Policy('objects'),
    'C': Policy('graph'),
    'D': Policy('graph', context=True),
    'E': Policy('graph', context=True, staged=True),
}
VERIFY = dict(min_inliers=12, min_overlap=.25, max_rmse=.065, matcher_mode='auto')


def encode(frame, mode):
    if mode == 'global':
        base = _GlobalIndex()
        base.add(frame)
        return base.encode(frame['id'])
    return _encode(frame)


class Directory:
    """An index per publisher session, reconstructed from delivered packets.

    In a reliable, instantaneous broadcast replay all subscribers see identical
    prefixes. Store that prefix once; debit every individual directed copy.
    """
    def __init__(self, mode):
        self.mode = mode
        self.indices = defaultdict(_GlobalIndex if mode == 'global' else ObjectIndex)
        self.sessions = {}
        self.keys = set()

    def ingest(self, owner, session, payload):
        if self.sessions.setdefault(owner, session) != session:
            raise ValueError('New session requires a fresh directory')
        key = self.indices[owner].add_encoded(payload)
        if key in self.keys:
            raise ValueError('Duplicate capture')
        self.keys.add(key)
        return key

    def nominate(self, owner, query, peer):
        if peer == owner or peer not in self.indices:
            return []
        rows = self.indices[owner].rank(query, self.indices[peer], self.mode)
        return [k for k, _ in rows[:2]]


def rankings(frames, mode):
    """Announce ties as one release batch. Never fill unused slots later."""
    from itertools import groupby
    directory = Directory(mode)
    previous = -np.inf
    orders, sizes = {}, {}
    for clock, batch in groupby(frames, key=lambda x:x['arrival_s']):
        if not np.isfinite(clock) or clock <= previous:
            raise ValueError('Invalid receipt clock')
        previous = clock
        now = list(batch)
        for f in now:
            data = encode(f, mode)
            key = directory.ingest(f['robot_id'], f['source_id'], data)
            sizes[key] = len(data)
        for f in now:
            for peer in sorted(directory.indices):
                if peer != f['robot_id']:
                    orders[f['id'], peer] = directory.nominate(f['robot_id'], f['id'], peer)
    return orders, sizes


def _json(obj):
    return json.dumps(obj, separators=(',', ':'), allow_nan=False).encode()


def _fields(frame):
    return {k: frame.get(k) for k in ('id', 'robot_id', 'source_id', 'session_id', 'stamp_ns')}


def _pack(header, arrays):
    return zlib.compress(_json(header) + b'\n' + b''.join(a.tobytes() for a in arrays), 1)


def pack(frame):
    """Split a lossless observation BEFORE knowing the outcome.

    Both D and E use these exact same packets. Stage 1 is sufficient for
    ORB/RootSIFT, original metric depth, view change and local odometry.
    Stage 2 carries lossless chroma residuals plus spatial conflict nodes.
    """
    gray = cv2.cvtColor(frame['rgb'], cv2.COLOR_BGR2GRAY)
    depth = np.asarray(frame['depth'])
    if depth.shape != gray.shape or depth.dtype != np.float32 or frame['rgb'].dtype != np.uint8:
        raise ValueError('Expected native uint8 BGR and aligned float32 depth')
    head = dict(_fields(frame), shape=gray.shape, K=frame['K'].tolist(),
                T_local_camera=frame['T_local_camera'].tolist())
    measurement = _pack(head, (gray, depth.astype('<f4', copy=False)))
    points, owners = [], []
    for node in _nodes(frame):
        owners.append([node.owner, len(node.points)])
        points.append(node.points.astype('<f8', copy=False))
    delta = frame['rgb'] - gray[..., None]  # modular uint8, exact inverse
    return measurement, _pack(owners, [delta, *points])


def unpack(measurement, context=None):
    raw, data = zlib.decompress(measurement).split(b'\n', 1)
    view = json.loads(raw)
    shape = tuple(view.pop('shape'))
    size = int(np.prod(shape))
    gray = np.frombuffer(data, 'u1', size).reshape(shape)
    view.update(K=np.asarray(view['K']), T_local_camera=np.asarray(view['T_local_camera']),
                depth=np.frombuffer(data, '<f4', offset=size).reshape(shape),
                rgb=cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    if context is not None:
        raw, data = zlib.decompress(context).split(b'\n', 1)
        offset = size*3
        view['rgb'] += np.frombuffer(data, 'u1', offset).reshape(*shape, 3)
        view['surfaces'] = []
        for owner, n in json.loads(raw):
            points = np.frombuffer(data, '<f8', 3*n, offset).reshape(n, 3)
            offset += 24*n
            # Only already eligible nodes were transmitted. No synthetic observations.
            view['surfaces'].append(dict(points_camera=points, quality=1., entity_id=owner))
        if offset != len(data):
            raise ValueError('Wrong surface payload length')
    return view


def sizes_and_audit(frame, pair):
    full = unpack(*pair)
    for k in ('K', 'rgb', 'depth', 'T_local_camera'):
        if not np.array_equal(frame[k], full[k], equal_nan=True):
            raise ValueError('Inexact evidence: '+k)
    mono = unpack(pair[0])
    if not np.array_equal(cv2.cvtColor(frame['rgb'], cv2.COLOR_BGR2GRAY), mono['rgb'][...,0]):
        raise ValueError('Changed verifier input')
    for a,b in zip(_nodes(frame), _nodes(full), strict=True):
        if b.owner != 'entity:'+a.owner or not np.array_equal(a.points, b.points):
            raise ValueError('Changed owner or coordinates')
    return tuple(map(len, pair))


def _nbytes(*fields):
    # A uint32 length prefix and the exact application header.
    return struct.calcsize('<I') + len(_json(fields))


class Lane:
    """One subscriber and one publisher; cost includes requests, misses and replies."""
    def __init__(self):
        self.payload = Counter()
        self.seen = set()

    def fetch(self, key, kinds, sizes):
        needed = [k for k in kinds if (key,k) not in self.seen]
        if not needed:
            return False
        self.payload['requests'] += _nbytes('get', key, needed)
        for k in needed:
            self.payload[k] += _nbytes(k, key) + sizes[0 if k=='geometry' else 1]
            self.seen.add((key,k))
        return True

    def charge_summary(self, key, size):
        self.payload['directory'] += _nbytes('announce', key) + size


def compare(policy, lane, query, target, sizes, receive, verifier):
    """Run a single scheduled check. Nothing outside a paid packet is a peer input.

    receive(kind) models a reliable response, not free access to peer arrays.
    The verifier may be the native function or its immutable pair cache.
    """
    parts = ['geometry'] if not policy.context or policy.staged else ['geometry', 'context']
    key = target
    lane.fetch(key, parts, sizes)
    simple = receive('geometry')
    if simple['id'] != key or simple['robot_id'] == query['robot_id']:
        raise ValueError('Invalid reply')
    fit = verifier(query, simple)
    if not fit.get('ok'):
        return None
    pose = np.asarray(fit['T_target_source'], dtype=float)
    verdict = None
    if policy.context:
        if policy.staged:
            lane.fetch(key, ['context'], sizes)
        peer = receive('context')
        verdict = assess(query, peer, pose)
    return dict(q=query['id'], t=key, T=pose.tolist(), context=verdict)

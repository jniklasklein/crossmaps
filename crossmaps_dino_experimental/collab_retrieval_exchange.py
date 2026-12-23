"""Causal two-peer E3 replay; no simulator labels, remote frame lookups or sockets.

Both peers send *deltas* (one summary per immutable retained capture). Each
shortlist is computed locally over summaries actually received so far, not over
the other rover's full index. The shortlist therefore costs no extra message.
Fetch full evidence once per distinct nominated peer frame. A completed check
is an opportunity to run the fixed verifier, NOT a pose or a successful match.
The scorer joins outcomes later, so every check pays the same padded return
message even for a rejected fit. No idle checks, post-alignment optimization,
sensor processing, verifier runtime or propagation delay is simulated.
"""
from collections import Counter, defaultdict, deque
from functools import lru_cache
import json
import math
import struct
import zlib

import numpy as np


FOLLOWUP = ('adjacent','reuse','witness')
_HEADER = 20 + 8 + 8  # modeled IPv4 + UDP + message/fragment IDs
_FRAGMENT = 1200
_RESULT = struct.Struct('!B14d')  # status + 3x4 rigid pose + two uncertainty scales


class _Radio:
    """Shared FIFO. Finish times reserve the channel; delivery is never early.

    Outages are [start, end) intervals on the event clock. A partially sent
    datagram costs the bytes already on air and is restarted after contact.
    No separate MAC overhead, loss outside outages or protocol ACKs.
    """
    def __init__(self, bps, outages, byte_cap, deadline_s):
        self.rate = bps / 8
        self.cap = byte_cap
        self.deadline = math.inf if deadline_s is None else deadline_s
        self.outages = deque(sorted(outages))
        self.inflight = deque()
        self.free = 0.
        self.expired = False
        self.wire = self.retries = self.lost_bytes = self.blocked = 0
        self.by_kind = Counter()
        self.by_sender = Counter()
        self.delivered = Counter()

    def _book(self, now, size):
        if self.expired:
            return None
        t = max(now, self.free)
        remaining = size
        while remaining:
            while self.outages and self.outages[0][0] <= t:
                t = max(t, self.outages.popleft()[1])
            if t > self.deadline:
                self.expired = True
                return None
            payload = min(remaining, _FRAGMENT)
            packet = payload + _HEADER
            if self.cap is not None and self.wire + packet > self.cap:
                return None
            end = t + packet / self.rate if self.rate else t
            interruption = self.outages[0][0] if self.outages else math.inf
            cutoff = min(self.deadline, interruption)
            if end > cutoff:
                sent = min(packet, max(0, int((cutoff - t) * self.rate)))
                self.wire += sent
                self.lost_bytes += sent
                self.free = t = cutoff
                if cutoff == self.deadline:
                    self.expired = True
                    return None
                self.retries += 1
                continue
            self.wire += packet
            remaining -= payload
            self.free = t = end
        return t

    def send(self, now, sender, recipient, kind, key, payload=b''):
        # Count exactly the serialized application message; transport headers
        # and partial datagrams are added in _book in both directions.
        meta = json.dumps([kind, sender, key], separators=(',', ':')).encode()
        packet = struct.pack('!I', len(meta)) + meta + payload
        before = self.wire
        finish = self._book(now, len(packet))
        self.by_kind[kind] += self.wire - before
        self.by_sender[sender] += self.wire - before
        if finish is None:
            self.blocked += 1
        else:
            self.inflight.append((finish, recipient, packet))

    def advance(self, now):
        while self.inflight and self.inflight[0][0] <= now:
            when, recipient, packet = self.inflight.popleft()
            n, = struct.unpack_from('!I', packet)
            kind, sender, key = json.loads(packet[4:4+n])
            self.delivered[kind] += 1
            recipient.receive(when, kind, sender, key, packet[4+n:])


def _encode_evidence(frame):
    """Preserve native samples exactly; never send masks, assignments or GT."""
    arrays = [np.ascontiguousarray(frame[k]) for k in ('rgb', 'depth', 'K', 'T_local_camera')]
    if any(a.dtype.kind not in 'fiu' for a in arrays):
        raise ValueError('non-numeric RGB-D evidence')
    metadata = {k: frame.get(k) for k in ('id', 'robot_id', 'source_id', 'session_id',
                                          'stamp_ns', 'calibration_id')}
    header = json.dumps([metadata, [(a.dtype.str, a.shape) for a in arrays]],
                        separators=(',', ':')).encode()
    return zlib.compress(b'\n'.join((header, b''.join(a.tobytes() for a in arrays))), level=1)


def _decode_evidence(payload):
    header, data = zlib.decompress(payload).split(b'\n', 1)
    frame, specs = json.loads(header)
    offset = 0
    for key, (dtype, shape) in zip(('rgb', 'depth', 'K', 'T_local_camera'), specs):
        array = np.frombuffer(data, dtype, math.prod(shape), offset).reshape(shape)
        frame[key] = array
        offset += array.nbytes
    return frame


class _GlobalIndex:
    """FP16 whole-image descriptor reference, using the existing feature space."""
    def __init__(self):
        self.features = {}

    def add(self, frame):
        desc = frame.get('global_descriptor')
        vec = np.asarray([] if desc is None else desc, dtype='<f2').reshape(-1)
        self.features[frame['id']] = (frame['feature_space_id'], vec)

    def encode(self, key):
        space, vec = self.features[key]
        return json.dumps([key, space]).encode() + b'\n' + vec.tobytes()

    def add_encoded(self, payload):
        header, data = payload.split(b'\n', 1)
        key, space = json.loads(header)
        self.features[key] = (space, np.frombuffer(data, dtype='<f2'))
        return key

    def rank(self, key, peer, mode):
        space, vec = self.features[key]
        a = vec.astype(np.float32)
        ranked = []
        for target, (other, desc) in peer.features.items():
            if space != other or desc.shape != a.shape:
                continue
            b = desc.astype(np.float32)
            norm = np.linalg.norm(a) * np.linalg.norm(b)
            if norm > 0 and math.isfinite(norm):
                ranked.append((target, float((a @ b) / norm)))
        return sorted(ranked, key=lambda x: (-x[1], x[0]))


@lru_cache(maxsize=8)
def _projection(width, limit):
    """Fixed Rademacher sketch. No data-dependent fitting or seed search."""
    rng = np.random.Generator(np.random.PCG64([1, width, limit]))
    signs = rng.integers(0, 2, size=(limit, width), dtype=np.int8)
    return (2 * signs - 1).astype(np.float32)


def _compact_summary(frame):
    """Transcode the top 8 reliability-sorted CMO1 rows, not the input masks.

    Both the local query and remote bank use this exact quantized payload.
    Preserve the IDs, support weights and camera-space centers. Descriptor
    widths belong to the feature space, not to the random sketch.
    """
    from collab_object_retrieval import HEADER, _encode, _pack_vector
    original = _encode(frame)
    version, n = HEADER.unpack_from(original)
    if version != b'CMO1':
        raise ValueError('unsupported compact input codec')
    offset = HEADER.size + n
    robot, source, key, space, rows = json.loads(original[HEADER.size:offset])
    data = bytearray()
    compact = []
    for track, weight, mm, dino, clip in rows[:8]:
        sizes = []
        for width, limit in ((dino, 96), (clip, 32)):
            vector = original[offset:offset+width]
            offset += width
            if width > limit:
                vec = np.frombuffer(vector, dtype=np.int8)
                vector = _pack_vector(np.einsum('ij,j->i', _projection(width, limit), vec))
            data.extend(vector)
            sizes.append(len(vector))
        if any(sizes):
            compact.append([track, weight, mm, *sizes])
    header = json.dumps([robot, source, key, space+':rp1-8x96x32', compact],
                        separators=(',', ':')).encode()
    return HEADER.pack(version, len(header)) + header + data


class _Peer:
    def __init__(self, source_id, mode, budget, radio, checks, admission, local_checks=None):
        if mode == 'global':
            index = _GlobalIndex
        else:
            from collab_object_retrieval import ObjectIndex
            index = ObjectIndex
        self.own = index()
        self.remote = index()
        self.source_id = source_id
        self.mode = mode
        self.admission = admission
        self.local_checks = local_checks
        self.policy = None
        if admission in FOLLOWUP:
            from collab_second_view import SecondView
            self.policy = SecondView(local_checks,budget,admission)
        self.budget = budget
        self.radio = radio
        self.checks = checks  # output only; never consulted for ranking
        self.frames = {}
        self.received = set()
        self.cache = {}
        self.pending = defaultdict(list)

    def send(self, now, kind, key, payload=b''):
        self.radio.send(now, self.source_id, self.other, kind, key, payload)

    def _admit(self, key, target, mode):
        # A queued or previously received image costs no new bulk transfer.
        if self.admission == 'fifo' or target in self.cache or target in self.pending:
            return True
        if self.pending:
            return False
        if self.admission in ('reciprocal', *FOLLOWUP):
            # Reverse query uses only the local copy of the transmitted prefix.
            # Require alternatives on both sides, not a trivial cold-start win.
            if min(len(self.received),len(self.frames)) < 3:
                return False
            reverse = self.remote.rank(target, self.own, mode)
            return bool(reverse) and reverse[0][0] == key
        return True

    def observe(self, frame):
        now = float(frame['arrival_s'])
        key = frame['id']
        self.frames[key] = frame
        if self.mode == 'compact':
            self.own.add_encoded(_compact_summary(frame))
        else:
            self.own.add(frame)
        self.send(now, 'summary', key, self.own.encode(key))
        rank_mode = 'graph' if self.mode == 'compact' else self.mode
        ranked = self.own.rank(key, self.remote, rank_mode) if self.received else []
        row = dict(source=key, time_s=now, available=len(self.received), targets=[])
        if self.policy:
            self.policy.remember(frame,row,ranked)
        for target, _ in ranked[:self.budget]:
            if target not in self.received:
                raise ValueError('ranked an undisclosed observation')
            if not self._admit(key, target, rank_mode):
                continue
            self.submit(now,row,target,'cache')
        if self.policy:
            self.policy.nominate(now,self.cache,self.pending,self.submit)
        return row

    def submit(self, now, row, target, basis):
        if target not in self.received or target in row['targets'] or len(row['targets'])>=self.budget:
            raise ValueError('Invalid or over-budget nomination')
        row['targets'].append(target)
        key = row['source']
        if target in self.cache:
            self.check(now,key,target,basis)
        else:
            if target not in self.pending:
                self.send(now,'request',target)
            self.pending[target].append(key)

    def receive(self, now, kind, sender, key, payload):
        if sender != self.other.source_id:
            raise ValueError('stale peer session')
        if kind == 'summary':
            if self.remote.add_encoded(payload) != key:
                raise ValueError('inconsistent frame identity')
            self.received.add(key)
        elif kind == 'request':
            self.send(now, 'evidence', key, _encode_evidence(self.frames[key]))
        elif kind == 'evidence':
            frame = _decode_evidence(payload)
            if frame['id'] != key or frame['source_id'] != sender:
                raise ValueError('inconsistent evidence')
            self.cache[key] = frame
            for i, query in enumerate(self.pending.pop(key)):
                self.check(now, query, key, 'coalesced' if i else 'fetched')
            if self.policy:
                self.policy.nominate(now,self.cache,self.pending,self.submit)
        elif kind == 'report':
            # Fixed-size placeholder for an offline-joined result, not a pose.
            _RESULT.unpack(payload)
        else:
            raise ValueError('unknown message')

    def check(self, now, query, key, basis):
        if self.local_checks:
            self.local_checks.measure(now,self.frames[query],self.cache[key])
        self.checks.append(dict(source=query, target=key, time_s=now, basis=basis))
        self.send(now, 'report', [query, key], bytes(_RESULT.size))


def replay_exchange(frames, mode, *, budget=2, bps=0, outages=(), byte_cap=None,
                    deadline_s=None, admission='fifo', check_factory=None):
    """Replay one immutable, already retained cohort, in supplied arrival order.

    Arrival times, outage intervals and optional deadline share one replay-clock
    axis in seconds. bps=0 means instantaneous service when connected. With no
    deadline, drain queued messages, including deliveries past the last capture.
    A deadline counts bytes actually sent through the cutoff, even for messages
    that never arrived. Queries beyond the deadline remain in the denominator.
    Start a new replay for a new session. No cache survives a run.
    """
    if admission in FOLLOWUP and check_factory is None:
        from collab_second_view import LocalChecks
        check_factory = LocalChecks
    if admission not in ('fifo', 'window', 'reciprocal', *FOLLOWUP):
        raise ValueError('unsupported request admission policy')
    if mode not in ('global', 'segments', 'objects', 'graph', 'compact'):
        raise ValueError('unsupported exchange mode')
    if not isinstance(budget, int) or budget < 0 or not math.isfinite(bps) or bps < 0:
        raise ValueError('invalid check or link budget')
    if byte_cap is not None and (not isinstance(byte_cap, int) or byte_cap < 0):
        raise ValueError('invalid byte cap')
    if deadline_s is not None and (not math.isfinite(deadline_s) or deadline_s < 0):
        raise ValueError('invalid deadline')
    outages = tuple(outages)
    if any(not (0 <= start < end and math.isfinite(end)) for start, end in outages):
        raise ValueError('invalid outage')
    frames = list(frames)
    sessions = {}
    seen = set()
    previous = 0.
    for frame in frames:
        now = float(frame['arrival_s'])
        if not math.isfinite(now) or now < previous or frame['id'] in seen:
            raise ValueError('expected unique frames in increasing arrival order')
        previous = now
        seen.add(frame['id'])
        session = (frame['robot_id'], frame.get('session_id'))
        if sessions.setdefault(frame['source_id'], session) != session:
            raise ValueError('source ID reused across sessions')
    if len(sessions) != 2 or len({v[0] for v in sessions.values()}) != 2:
        raise ValueError('expected one session per rover in a two-rover replay')

    checks, queries = [], []
    radio = _Radio(bps, outages, byte_cap, deadline_s)
    peers = {source: _Peer(source, mode, budget, radio, checks, admission,
                          check_factory() if check_factory else None) for source in sessions}
    left, right = peers.values()
    left.other, right.other = right, left
    for frame in frames:
        now = float(frame['arrival_s'])
        if now > radio.deadline:
            queries.append(dict(source=frame['id'], time_s=now, available=0,
                                targets=[], past_deadline=True))
            continue
        radio.advance(now)
        queries.append(peers[frame['source_id']].observe(frame))
    radio.advance(radio.deadline)
    scheduled = sum(len(q['targets']) for q in queries)
    result = dict(mode=mode, bps=bps, budget=budget, byte_cap=byte_cap, outages=outages,
                  deadline_s=deadline_s, wire_bytes=radio.wire, bytes_by_kind=dict(radio.by_kind),
                  bytes_by_sender=dict(radio.by_sender), delivered=dict(radio.delivered),
                  interrupted_bytes=radio.lost_bytes, fragment_retries=radio.retries,
                  undelivered_messages=radio.blocked, scheduled=scheduled,
                  missing_checks=scheduled-len(checks), queries=queries, checks=checks)
    if check_factory:
        result['first_local'] = {k:p.local_checks.first for k,p in peers.items() if p.local_checks.first}
        result['witness_jobs'] = [j for p in peers.values() if p.policy for j in p.policy.audits]
    # Break the two-way reference immediately; cohorts include full RGB-D.
    left.other = right.other = None
    result['admission'] = admission
    return result

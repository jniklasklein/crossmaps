"""Causal pre-alignment retrieval. No pose, identity or acceptance authority.

An ObjectIndex belongs to one source session. Insert only observations already
available at the decision time. A new copy of a frame replaces its postings;
removing a frame also removes its influence on multi-view appearance. Rebuild
from the retained prefix on restore (never from the final shared entity graph).

Both local and remote paths consume the same quantized observations. The wire
unit is one independent frame, not the entire dictionary or a pickled backend.
"""
from collections import defaultdict
from dataclasses import dataclass
import json
import struct

import numpy as np


MODES = ('segments', 'objects', 'graph')
MAX_ROWS = 24
MAX_VIEWS = 3
MAX_DIM = 2048
MAX_HEADER = 16_384
HEADER = struct.Struct('<4sH')


@dataclass(frozen=True, eq=False)
class _Patch:
    track: str
    quality: float
    center: np.ndarray
    dino: np.ndarray | None
    clip: np.ndarray | None


def _pack_vector(value):
    if value is None:
        return b''
    vec = np.asarray(value, dtype=np.float32).reshape(-1)
    if not 0 < vec.size <= MAX_DIM or not np.isfinite(vec).all():
        return b''
    peak = np.max(np.abs(vec))
    # Cosine is scale invariant. No per-vector scale or zero point is required.
    return np.rint(vec / peak * 127).astype(np.int8).tobytes() if peak else b''


def _encode(frame):
    candidates = []
    for surface in frame.get('surfaces', ()):
        owner = surface.get('entity_id')
        quality = float(surface.get('quality', 0))
        if (not .3 <= quality <= 1 or surface.get('recognition_only')
                or str(owner).startswith(('mask:', 'floor:', 'wall:'))):
            continue
        pts = np.asarray(surface.get('points_camera'), dtype=np.float32)
        if pts.ndim != 2 or pts.shape[1] != 3:
            continue
        pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0)]
        if len(pts) < 3:
            continue
        # Do not let a tiny, high-confidence mask crowd out a larger observation.
        reliability = quality * min(1., (len(pts) / 24) ** .5)
        candidates.append((reliability, surface, pts))
    rows, data = [], bytearray()
    for weight, surface, pts in sorted(candidates, key=lambda x: -x[0]):
        dino, clip = (_pack_vector(surface.get(key)) for key in ('dino', 'clip'))
        if not (dino or clip):
            continue
        entity = surface.get('entity_id')
        track = 'e:' + str(entity) if entity is not None else 's:' + str(surface['local_id'])
        center = np.rint(1000 * np.median(pts, axis=0)).astype(int)
        rows.append([track, max(1, round(255 * weight)), center.tolist(), len(dino), len(clip)])
        data.extend(dino)
        data.extend(clip)
        if len(rows) == MAX_ROWS:
            break
    header = json.dumps([frame['robot_id'], frame.get('source_id') or frame['session_id'],
                         frame['id'], frame['feature_space_id'], rows],
                        separators=(',', ':'), allow_nan=False).encode()
    if len(header) > MAX_HEADER:
        raise ValueError('Object retrieval metadata too large')
    return HEADER.pack(b'CMO1', len(header)) + header + data


def _decode(payload):
    if not isinstance(payload, bytes) or len(payload) < HEADER.size:
        raise ValueError('Missing object summary header')
    version, n = HEADER.unpack_from(payload)
    offset = HEADER.size + n
    if version != b'CMO1' or n > MAX_HEADER or not offset <= len(payload) <= offset + MAX_ROWS * MAX_DIM * 2:
        raise ValueError('Invalid object summary format or size')

    def vector(size):
        nonlocal offset
        if type(size) is not int or not 0 <= size <= MAX_DIM:
            raise ValueError('Invalid descriptor dimensions')
        if not size:
            return None
        vec = np.frombuffer(payload, dtype=np.int8, count=size, offset=offset).astype(np.float32)
        offset += size
        norm = np.linalg.norm(vec)
        if not norm:
            raise ValueError('Empty descriptor')
        return vec / norm

    try:
        fields = json.loads(payload[HEADER.size:offset].decode())
        robot, source, fid, space, rows = fields
        if (not isinstance(fields, list) or not all(isinstance(s, str) and s for s in fields[:4])
                or not isinstance(rows, list) or len(rows) > MAX_ROWS):
            raise ValueError('Missing object summary identifiers or rows')
        patches = []
        for track, weight, mm, d, c in rows:
            if (not isinstance(track, str) or not track.startswith(('e:', 's:'))
                    or type(weight) is not int or not 1 <= weight <= 255
                    or not isinstance(mm, list) or len(mm) != 3
                    or not all(type(v) is int and abs(v) <= 1_000_000 for v in mm)
                    or mm[2] <= 0 or not (d or c)):
                raise ValueError('Invalid object summary measurement')
            patches.append(_Patch(track, weight / 255, np.asarray(mm) * .001, vector(d), vector(c)))
        if offset != len(payload):
            raise ValueError('Unexpected object summary data')
    except (TypeError, RecursionError, OverflowError) as exc:
        raise ValueError('Malformed object summary') from exc
    return (robot, source), fid, space, patches


def _similarities(left, right):
    """Local or peer patches; do not compare incompatible descriptor dimensions."""
    shape = (len(left), len(right))
    total, mass = np.zeros(shape, np.float32), np.zeros(shape, np.float32)
    for name, weight, floor in (('dino', .8, .55), ('clip', .2, .75)):
        def by_dimension(rows):
            grouped = defaultdict(list)
            for idx, row in enumerate(rows):
                vec = getattr(row, name)
                if vec is not None:
                    grouped[len(vec)].append(idx)
            return grouped

        a, b = by_dimension(left), by_dimension(right)
        for dim in a.keys() & b.keys():
            ia, ib = a[dim], b[dim]
            va = np.stack([getattr(left[i], name) for i in ia])
            vb = np.stack([getattr(right[i], name) for i in ib])
            sim = np.einsum('ik,jk->ij', va, vb)
            # CLIP is semantically broad. Discount common background similarity.
            index = np.ix_(ia, ib)
            total[index] += weight * np.clip((sim - floor) / (1. - floor), 0., 1.)
            mass[index] += weight
    return total / np.maximum(mass, .5)


def _representatives(rows):
    """Keep distinct high-quality prototypes, not repeated identical sightings."""
    selected = []
    for row in sorted(rows, key=lambda r: -r.quality):
        if not selected or _similarities([row], selected).max() < .9:
            selected.append(row)
            if len(selected) == MAX_VIEWS:
                break
    return selected


def _view_votes(query, targets, own, peer, space, pool):
    """Direct appearance plus bounded support from the two local memories."""
    expanded = list(query)
    if pool:
        for owner in dict.fromkeys(p.track for p in query):
            expanded.extend(own._views(space, owner))
    sims = _similarities(expanded, targets)
    if not pool:
        return sims
    direct = sims[:len(query)]
    # Track prototypes are references to existing postings. Compare each
    # appearance once, then route the strongest support to its other frames.
    qidx = {p: i for i, p in enumerate(expanded)}
    tidx = {p: j for j, p in enumerate(targets)}
    best = direct.copy()
    for i, row in enumerate(query):
        for p in own._views(space, row.track):
            np.maximum(best[i], sims[qidx[p]], out=best[i])
    alternatives = best.copy()
    for j, row in enumerate(targets):
        for p in peer._views(space, row.track):
            np.maximum(alternatives[:, j], best[:, tidx[p]], out=alternatives[:, j])
    # Preserve the measured view: borrowed support alone has limited weight.
    return .60 * direct + .40 * alternatives


def _graph_weights(left, right):
    """Compare within-frame edges, including how each camera views the edge."""
    def edges(xyz):
        lengths = np.linalg.norm(xyz[:, None] - xyz[None, :], axis=2)
        ranges = np.linalg.norm(xyz, axis=1)
        # Signed depth ordering changes when seen from the other side.
        slopes = (ranges[:, None] - ranges[None, :]) / np.maximum(lengths, .12)
        return lengths, slopes

    a, sa = edges(np.array(left))
    b, sb = edges(np.array(right))
    residual = (a - b) / (.15 + .12 * np.minimum(a, b))
    compatible = np.exp(-.5 * (residual ** 2 + ((sa - sb) / .8) ** 2))
    # Nearby fragments of one surface are not independent landmarks.
    compatible[np.minimum(a, b) < .12] = 0.
    return .45 + .55 * np.sum(compatible, axis=1) / (len(left) - 1)


def _score(query, target, weights, mode):
    """One-to-one votes within a frame, not a sum over all similar patches."""
    used_q, used_t, votes, left, right = set(), set(), [], [], []
    for pos in np.argsort(-weights.ravel(), kind='stable'):
        i, j = divmod(int(pos), len(target))
        value = float(weights[i, j])
        if value <= 0:
            break
        a, b = query[i], target[j]
        qid, tid = (i, j) if mode == 'segments' else (a.track, b.track)
        if qid in used_q or tid in used_t:
            continue
        used_q.add(qid)
        used_t.add(tid)
        votes.append(value)
        left.append(a.center)
        right.append(b.center)
        if len(votes) == 6:
            break
    if mode == 'graph' and len(votes) > 1:
        votes = np.asarray(votes) * _graph_weights(left, right)
    return float(sum(votes)) / 6.


class ObjectIndex:
    """One session's retained prefix. The owner calls remove on eviction."""

    def __init__(self):
        self._source = None
        self._frames = {}
        self._tracks = defaultdict(dict)
        self._banks = {}

    def _views(self, space, owner):
        key = space, owner
        if key not in self._banks:
            self._banks[key] = _representatives(self._tracks[key].values())
        return self._banks[key]

    def add(self, frame):
        return self.add_encoded(_encode(frame))

    def add_encoded(self, payload):
        source, fid, space, rows = _decode(payload)
        if self._source is not None and source != self._source:
            raise ValueError('ObjectIndex cannot mix source sessions')
        self._source = source
        self.remove(fid)
        self._frames[fid] = space, rows, payload
        # Rows are quality-sorted. One frame contributes at most one prototype
        # per track even when several of its parts have separate surface masks.
        for row in reversed(rows):
            key = space, row.track
            self._tracks[key][fid] = row
            self._banks.pop(key, None)
        return fid

    def encode(self, frame_id):
        return self._frames[frame_id][2]

    def remove(self, frame_id):
        old = self._frames.pop(frame_id, None)
        if old is not None:
            space, rows, _ = old
            for track in {r.track for r in rows}:
                key = space, track
                del self._tracks[key][frame_id]
                if not self._tracks[key]:
                    del self._tracks[key]
                self._banks.pop(key, None)

    def rank(self, query_id, peer_index, mode):
        """Return (frame ID, retrieval score) in decreasing order, not poses."""
        if mode not in MODES:
            raise ValueError('Unknown object retrieval mode')
        if (query_id not in self._frames or not peer_index._frames
                or self._source[0] == peer_index._source[0]):
            return []
        space, query, _ = self._frames[query_id]
        frames = [(fid, rows) for fid, (peer_space, rows, _) in peer_index._frames.items()
                  if space == peer_space and rows]
        if not query or not frames:
            return []
        targets = [row for _, rows in frames for row in rows]
        weights = _view_votes(query, targets, self, peer_index, space, mode != 'segments')
        # Downweight cues that have strong rivals throughout this peer's map.
        # Common objects still participate; this is not a localization veto.
        starts = np.cumsum([0] + [len(rows) for _, rows in frames[:-1]])
        common = np.mean(np.maximum.reduceat(weights, starts, axis=1) >= .5, axis=1)
        weights *= (np.sqrt([p.quality for p in query]) / (1 + common))[:, None]
        weights *= np.sqrt([p.quality for p in targets])
        ranked = []
        for (fid, rows), start in zip(frames, starts):
            score = _score(query, rows, weights[:, start:start+len(rows)], mode)
            if score > 0:
                ranked.append((fid, score))
        return sorted(ranked, key=lambda item: (-item[1], item[0]))

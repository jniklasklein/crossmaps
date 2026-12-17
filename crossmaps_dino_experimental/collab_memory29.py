"""Causal multi-view memory for one local source, replicated by ordered deltas.

A part is a local segment, not a mask ID or a shared object. A new assignment
reindexes its observations from that point onward, never a previous decision.
Both peers run the same reducer over exactly the transmitted measurements.
No RGB-D, peer transforms, external poses or semantic labels are required.
"""
from collections import defaultdict, deque
from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
import struct

import numpy as np

from collab_evaluation import rigid
from collab_object_retrieval import MAX_DIM, MAX_HEADER, MAX_ROWS, MAX_VIEWS, _pack_vector


_HEADER = struct.Struct('<4sH')
_RECENT = 24


@dataclass(frozen=True, eq=False)
class View:
    pose: np.ndarray
    tracks: tuple
    image: np.ndarray
    K: np.ndarray
    width: int
    height: int
    size: int


@dataclass(frozen=True, eq=False)
class Node:
    xyz: np.ndarray
    sigma: float
    quality: float
    stability: float
    count: int
    features: np.ndarray
    views: tuple


@dataclass
class _Part:
    track: str
    views: list = field(default_factory=list)
    samples: deque = field(default_factory=lambda: deque(maxlen=_RECENT))
    bank: list = field(default_factory=list)


def _insert(bank, quality, vector):
    """Keep distinct directions; don't refresh on near-duplicate sightings."""
    if bank:
        sims = [float(desc @ vector) for _, desc in bank]
        best = int(np.argmax(sims))
        if sims[best] >= .92:
            return best if quality >= bank[best][0] + .08 else None
        if len(bank) >= MAX_VIEWS:
            weakest = min(range(len(bank)), key=lambda j: bank[j][0])
            return weakest if quality > bank[weakest][0] else None
    return len(bank)


def _unit(values):
    vec = values.astype(np.float32)
    norm = np.linalg.norm(vec)
    if not norm or not np.isfinite(norm):
        raise ValueError('Missing or non-finite memory descriptor')
    return vec / norm


def _patches(frame, pose):
    """Select up to 24 different segments. Unknown owners remain separate."""
    found = {}
    for row in frame.get('surfaces', ()):
        entity = row.get('entity_id')
        quality = float(row.get('quality', 0))
        if (row.get('recognition_only') or not .3 <= quality <= 1
                or str(entity).startswith(('mask:', 'floor:', 'wall:'))
                or row.get('local_id') in (None, '')):
            continue
        pts = np.asarray(row.get('points_camera'), dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            continue
        pts = pts[np.isfinite(pts).all(axis=1) & (pts[:, 2] > 0)]
        raw = _pack_vector(row.get('dino'))
        if len(pts) < 3 or not raw:
            continue
        part = str(row['local_id'])
        label = 's:'+part if entity in (None, '') else 'e:'+str(entity)
        weight = max(1, round(255 * quality * min(1., (len(pts)/24)**.5)))
        if part in found and found[part][0] >= weight:
            continue
        center = np.median(pts, axis=0)
        xyz = pose[:3, :3] @ center + pose[:3, 3]
        radius = np.median(np.linalg.norm(pts-center, axis=1))
        found[part] = weight, label, np.rint(1000*xyz).astype(int).tolist(), round(1000*radius), raw
    return sorted(found.items(), key=lambda p: (-p[1][0], p[0]))[:MAX_ROWS]


def _node(parts, order):
    """One vote per capture, not per fragment. Sigma describes observed
    surface ambiguity and dispersion, not a calibrated pose covariance.
    """
    samples, views, prototypes = {}, set(), []
    for part in parts:
        views.update(part.views)
        prototypes.extend(part.bank)
        for fid, q, center, radius in part.samples:
            if fid not in samples or samples[fid][0] < q:
                samples[fid] = q, center, radius
    keys = sorted(views, key=order.get)
    recent = [samples[k] for k in keys[-_RECENT:]]
    xyz = np.stack([r[1] for r in recent])
    center = np.median(xyz, axis=0)
    spread = float(np.sqrt(np.mean(np.minimum(1., np.linalg.norm(xyz-center, axis=1))**2)))
    radius = float(np.median([r[2] for r in recent]))
    quality = float(np.mean([r[0] for r in recent]))
    sigma = min(1., .03 + .10*(1-quality) + .25*radius + spread)
    stability = (len(keys)/(len(keys)+2)) / (1 + (spread/.25)**2)
    bank = []
    for quality0, desc in sorted(prototypes, key=lambda x: -x[0]):
        if all(desc @ other < .92 for other in bank):
            bank.append(desc)
            if len(bank) == MAX_VIEWS:
                break
    return Node(center, sigma, quality, stability, len(keys), np.stack(bank), tuple(keys))


class Memory:
    """One publisher session. A replica joins by replaying the packet prefix.

    View postings grow with the retained archive. Keep at most 24 geometric
    samples and three appearance prototypes per part, not dense surface data.
    """
    def __init__(self, owner: str, session: str):
        if not all(isinstance(s, str) and s for s in (owner, session)):
            raise ValueError('Expected owner and session')
        self.owner, self.session = owner, session
        self.nodes, self.views = {}, {}
        self._parts, self._order, self._by_view = {}, {}, {}
        self._members = defaultdict(set)
        self.space = self._dims = self._previous = None

    def publish(self, frame: dict) -> bytes:
        if (frame['robot_id'] != self.owner
                or self.session not in (frame.get('source_id'), frame.get('session_id'))):
            raise ValueError('Wrong source for memory')
        height, width = frame['depth'].shape[:2]
        pose = rigid(frame['T_local_camera'])
        image = np.asarray(frame['global_descriptor'], dtype='<f2').reshape(-1)
        data, rows = bytearray(image.tobytes()), []
        for part, (q, label, mm, radius, raw) in _patches(frame, pose):
            bank = self._parts[part].bank if part in self._parts else []
            slot = _insert(bank, q/255, _unit(np.frombuffer(raw, np.int8)))
            if slot is not None:
                data.extend(raw)
            rows.append([part, label, mm, radius, q, 0 if slot is None else len(raw)])
        header = json.dumps([self.owner, self.session, len(self.views), self._previous,
                             frame['id'], frame['feature_space_id'], pose[:3].tolist(),
                             np.asarray(frame['K']).tolist(), width, height,
                             frame.get('geometry_bytes', 0), len(image), rows],
                            allow_nan=False, separators=(',', ':')).encode()
        if len(header) > MAX_HEADER:
            raise ValueError('Oversize memory header')
        packet = _HEADER.pack(b'CMM1', len(header)) + header + data
        self.ingest(packet)
        return packet

    def _parse(self, packet):
        if not isinstance(packet, bytes) or len(packet) < _HEADER.size:
            raise ValueError('Missing memory delta')
        magic, n = _HEADER.unpack_from(packet)
        offset = n + _HEADER.size
        if (magic != b'CMM1' or n > MAX_HEADER
                or not offset <= len(packet) <= offset+(2+MAX_ROWS)*MAX_DIM):
            raise ValueError('Bad memory packet')
        owner, session, seq, prev, fid, space, pose, K, w, h, size, dim, rows = json.loads(
            packet[_HEADER.size:offset].decode())
        if (owner != self.owner or session != self.session or type(seq) is not int
                or seq != len(self.views) or prev != self._previous):
            raise ValueError('Missing, duplicate, reordered or foreign memory delta')
        if (not all(isinstance(v, str) and v for v in (fid, space)) or fid in self.views
                or self.space not in (None, space) or not isinstance(rows, list) or len(rows) > MAX_ROWS
                or not all(type(v) is int and v > 0 for v in (w, h, dim)) or dim > MAX_DIM
                or type(size) is not int or not 0 <= size <= 2**32-1):
            raise ValueError('Bad view metadata')
        pose = rigid([*pose, [0, 0, 0, 1]])
        K = np.asarray(K, dtype=float)
        if (K.shape != (3, 3) or not np.isfinite(K).all() or min(K[0,0], K[1,1]) <= 0
                or not np.allclose(K[2], [0,0,1])):
            raise ValueError('Invalid intrinsics')
        image = _unit(np.frombuffer(packet, '<f2', count=dim, offset=offset))
        offset += 2*dim
        patch_dim = self._dims[1] if self._dims else None
        updates = {}
        for part, label, mm, radius, q, d in rows:
            if (not isinstance(part, str) or not part or part in updates
                    or not isinstance(label, str) or not (label=='s:'+part or
                         (label.startswith('e:') and len(label)>2))
                    or type(q) is not int or not 1 <= q <= 255 or type(d) is not int or not 0 <= d <= MAX_DIM
                    or type(radius) is not int or not 0 <= radius <= 1_000_000
                    or not isinstance(mm, list) or len(mm)!=3
                    or not all(type(v) is int and abs(v)<=1_000_000 for v in mm)):
                raise ValueError('Invalid memory measurement')
            bank = self._parts[part].bank.copy() if part in self._parts else []
            if d:
                if patch_dim not in (None, d):
                    raise ValueError('Changed part descriptor dimension')
                patch_dim = d
                vec = _unit(np.frombuffer(packet, np.int8, count=d, offset=offset))
                offset += d
                slot = _insert(bank, q/255, vec)
                if slot is None:
                    raise ValueError('Redundant memory prototype')
                bank[slot:slot+1] = [(q/255, vec)]
            if not bank:
                raise ValueError('Missing first appearance')
            updates[part] = label, bank, (fid, q/255, np.asarray(mm)*.001, radius*.001)
        if offset != len(packet) or (self._dims and self._dims[0] != dim):
            raise ValueError('Wrong memory payload length or image dimension')
        return space, (dim,patch_dim), fid, View(pose, (), image, K, w, h, size), updates

    def ingest(self, packet: bytes) -> None:
        # Parse a whole delta before changing any posting or revision.
        try:
            space, dims, fid, view, updates = self._parse(packet)
        except (TypeError, OverflowError, RecursionError) as exc:
            raise ValueError('Malformed memory delta') from exc
        self.space, self._dims = space, dims
        self._order[fid] = len(self.views)
        self.views[fid] = view
        self._by_view[fid] = tuple(updates)
        affected, relabel = set(), {fid}
        for key, (label, bank, sample) in updates.items():
            part = self._parts.setdefault(key, _Part(label))
            if part.track != label:
                affected.add(part.track)
                self._members[part.track].remove(key)
                relabel.update(part.views)
                part.track = label
            affected.add(label)
            self._members[label].add(key)
            part.bank = bank
            part.samples.append(sample)
            part.views.append(fid)
        for k in relabel:
            labels = dict.fromkeys(self._parts[p].track for p in self._by_view[k])
            self.views[k] = replace(self.views[k], tracks=tuple(labels))
        for label in sorted(affected):
            if self._members[label]:
                self.nodes[label] = _node([self._parts[k] for k in sorted(self._members[label])],
                                          self._order)
            else:
                del self._members[label]
                del self.nodes[label]
        self._previous = sha256(packet).hexdigest()[:32]

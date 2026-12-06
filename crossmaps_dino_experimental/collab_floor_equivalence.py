"""Reversible, source-local physical floor aliases from retained camera evidence.

An alias means a continuously measured walkable surface, not the same paint,
semantic class, or logical room. It is never a cross-rover identity constraint.
Neither the raw tracks nor their observations are modified. Rebuild from the
current scope on eviction, undo, or a different run.
"""
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass
import math
import weakref

import cv2
import numpy as np

from collab_floor_tracks import _floor_mask, _matches_floor_support
from collab_geometry import pose_delta, valid_transform


def _floor_surfaces(frame):
    return [s for s in frame.get('surfaces', ()) if str(s.get('entity_id', '')).startswith('floor:')]


def _serial(owner):
    # SourceFloorTracks allocates these monotonically within one source session.
    # The first *retained* capture can disappear; the serial cannot change.
    s = str(owner).removeprefix('floor:')
    return int(s) if s.isascii() and s.isdecimal() and 0 < len(s) < 10 and s[0] != '0' else None


def _packed(ij):
    # Signed 32-bit XY coordinates, reversibly packed into 64 bits.
    x, y = ij.astype(np.int64).T
    return set(((x << 32) | (y & 0xffffffff)).tolist())


def _patches(xyz):
    fine = np.floor(xyz[:, :2] / .075).astype(np.int64)
    lo = fine.min(0)
    shape = fine.max(0) - lo + 1
    if np.any(shape > 256):  # a single <5 m depth image cannot span this
        return ()
    image = np.zeros(tuple(shape), np.uint8)
    image[tuple((fine - lo).T)] = 1
    n, labels, stats, _ = cv2.connectedComponentsWithStats(image, connectivity=4)
    return tuple(_packed((np.argwhere(labels == i) + lo) // 2) for i in range(1, n)
                 if stats[i, cv2.CC_STAT_AREA] >= 16)


def _contact(measured, history):
    both = measured.intersection(history)
    if len(both) < max(5, .13 * len(measured)):
        return None
    raw = np.fromiter(both, dtype=np.int64)
    xy = np.column_stack((raw >> 32, (raw & 0xffffffff).astype(np.int32))) * .15
    # Two-dimensional evidence; grazing one narrow straight boundary is insufficient.
    return both if np.linalg.eigvalsh(np.cov(xy.T))[0] >= .065**2 else None


@dataclass(eq=False)
class _Observation:
    fid: str
    stamp: int
    rgb_stamp: int
    seq: int
    owner: str | None
    pose: np.ndarray
    thumb: np.ndarray
    height: float
    cells: set
    patches: tuple


def _measure(f):
    chain = f.get('pose_quality')
    if not isinstance(chain, dict) or chain.get('integration_allowed') is False:
        return None
    base = (chain.get('capture_chain') or {}).get('base_frame', '')
    if str(base).split('/')[-1] != 'base_footprint':
        return None
    try:
        pose, mount = valid_transform(f.get('T_local_camera')), valid_transform(f.get('T_camera_base'))
    except (TypeError, ValueError):
        return None
    depth, K, rgb = (np.asarray(f.get(k)) for k in ('depth', 'K', 'rgb'))
    if ((pose @ mount)[2, 2] < .98 or np.abs(pose[:3, 3]).max() > 1e6 or depth.ndim != 2
            or not depth.size or K.shape != (3, 3) or not np.isfinite(K).all()
            or min(K[0, 0], K[1, 1]) <= 0 or rgb.shape != depth.shape + (3,) or rgb.dtype != np.uint8):
        return None
    surfaces = _floor_surfaces(f)
    if len(surfaces) > 1 or (surfaces and _serial(surfaces[0]['entity_id']) is None):
        return None
    result = _floor_mask(depth, K, mount)
    if result is None:
        return None
    _, mask, measured = result
    if surfaces and not _matches_floor_support(surfaces[0], mask, depth, K):
        return None
    xyz = measured @ pose[:3, :3].T + pose[:3, 3]
    if not np.isfinite(xyz).all() or np.abs(xyz).max() > 1e6:
        return None
    cells = _packed(np.floor(xyz[:, :2] / .15))
    if len(cells) < 12:
        return None
    gray = cv2.resize(cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)
    thumb = (gray - gray.mean()) / max(10., float(gray.std()))
    return _Observation(f['id'], f['stamp_ns'], f.get('rgb_stamp_ns') or f['stamp_ns'], f['seq'],
                        surfaces[0]['entity_id'] if surfaces else None, pose, thumb,
                        float(np.median(xyz[:, 2])), cells, _patches(xyz))


class FloorEquivalenceCache:
    """Per-backend/run cache for immutable retained captures; never holds RGB-D.

    Only clipped footprints and small thumbnails are retained. Weak references
    detect capture buffer replacement; poses/calibration are compared by value.
    If a caller edits a capture array in place, clear the cache before re-use.
    """
    def __init__(self, limit=256):
        self._entries = OrderedDict()
        self.limit = max(0, min(512, int(limit)))

    def clear(self):
        self._entries.clear()

    def _get(self, f):
        key = (f['robot_id'], f['session_id'], f['id'])
        floors = _floor_surfaces(f)
        bufs = [f.get('rgb'), f.get('depth')] + [s.get('points_camera') for s in floors]
        if not all(isinstance(buf, np.ndarray) for buf in bufs):
            return _measure(f)
        q = f.get('pose_quality')
        chain = q.get('capture_chain') if isinstance(q, dict) else None
        signature = (f['stamp_ns'], f.get('rgb_stamp_ns'), f['seq'],
                     tuple(str(s['entity_id']) for s in floors), (chain or {}).get('base_frame'),
                     q.get('integration_allowed') if isinstance(q, dict) else False,
                     *(None if f.get(k) is None else np.asarray(f[k]).tobytes()
                       for k in ('T_local_camera', 'T_camera_base', 'K')))
        saved = self._entries.get(key)
        if saved and saved[0] == signature and len(bufs) == len(saved[1]) and all(
                ref() is buf for ref, buf in zip(saved[1], bufs)):
            self._entries.move_to_end(key)
            return saved[2]
        result = _measure(f)
        if self.limit:
            self._entries[key] = (signature, [weakref.ref(buf) for buf in bufs], result)
            self._entries.move_to_end(key)
            if len(self._entries) > self.limit:
                self._entries.popitem(last=False)
        return result


def _independent(a, b):
    if a.fid == b.fid or a.rgb_stamp == b.rgb_stamp or a.stamp == b.stamp or a.seq == b.seq:
        return False
    d, angle = pose_delta(a.pose, b.pose)
    return (d >= .12 or angle >= math.radians(6.)) and np.abs(a.thumb - b.thumb).mean() >= .12


def _source_pairs(robot, session, observations):
    history = {}  # raw owner -> measured cell -> first capture that contributed it
    heights, witnesses, certificates = {}, defaultdict(list), {}
    seen_fids, seen_stamps = set(), set()
    for o in observations:
        if o.fid in seen_fids or o.rgb_stamp in seen_stamps:
            continue
        seen_fids.add(o.fid)
        seen_stamps.add(o.rgb_stamp)
        contacts = [u for u, cells in history.items() if abs(heights[u] - o.height) < .045 and _contact(o.cells, cells)]
        # A third owner on this view is ambiguity, not proof of transitive equality.
        if len(contacts) == 2 and (o.owner is None or o.owner in contacts):
            a, b = pair = tuple(sorted(contacts))
            if pair not in certificates:
                for patch in o.patches:
                    left = _contact(patch, history[a].keys() - history[b].keys())
                    if not left:
                        continue
                    right = _contact(patch, history[b].keys() - history[a].keys())
                    if not right:
                        continue
                    w = dict(frame_id=o.fid, seq=o.seq, stamp_ns=o.stamp,
                             exclusive_cells={a: len(left), b: len(right)},
                             earlier_owner_frames={a: sorted({history[a][c] for c in left}),
                                                   b: sorted({history[b][c] for c in right})})
                    peer = next((old for other, old in witnesses[pair] if _independent(other, o)), None)
                    if peer is not None:
                        certificates[pair] = [peer, w]
                    else:
                        witnesses[pair].append((o, w))
                    break
        if o.owner is not None:
            if o.owner not in history:
                if len(history) >= 16:
                    continue
                history[o.owner] = {}
                heights[o.owner] = o.height
            h = history[o.owner]
            if abs(heights[o.owner] - o.height) < .045 and len(h.keys() | o.cells) <= 6000:
                for cell in o.cells:
                    h.setdefault(cell, o.fid)
    degree = Counter(u for pair in certificates for u in pair)
    return [dict(robot_id=robot, session_id=session, local_ids=list(pair),
                 canonical_local_id=min(pair, key=_serial),
                 reason='independent_measured_floor_bridges', witnesses=ws)
            for pair, ws in sorted(certificates.items()) if all(degree[u] == 1 for u in pair)]


def floor_equivalences(frames, *, cache=None):
    """Return disjoint directly witnessed alias pairs in *this* retained scope.

    Pass the active sessions' retained frame values, never a persistent registry
    of accepted IDs. The first allocated source owner is canonical; raw IDs remain
    addressable. Unsupported chains, shared appearances, remote patches and
    ground truth do not confer local ownership.
    """
    by_source = defaultdict(list)
    for f in frames:
        by_source[f['robot_id'], f['session_id']].append(f)
    rows = []
    for (r, sid), source in sorted(by_source.items()):
        if len({str(s['entity_id']) for f in source for s in _floor_surfaces(f)}) < 2:
            continue
        ordered = sorted(source, key=lambda f: (f['stamp_ns'], f['seq'], f['id']))
        observations = ((cache._get(f) if cache is not None else _measure(f)) for f in ordered)
        rows.extend(_source_pairs(r, sid, (x for x in observations if x is not None)))
    return rows

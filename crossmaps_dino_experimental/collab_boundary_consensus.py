"""A reversible *measured surface* ownership veto, not an identity/link estimator.

Callers supply points transformed by their estimated capture-time camera poses,
and integer owners in a common namespace (+ shared, - specific local, 0 unknown).
No boxes, interpolated pixels, simulation labels, or unobserved free space vote.
An alternative local ID is only a useful conflict on its own rover. The output
abstains; it never paints another object's ID or mutates the original mask.

Replacement registration/membership: re-observe the capture with the corrected
pose/labels, or forget its vote. Re-query to obtain the current boundary.
"""
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np


@dataclass
class _View:
    rover: str
    origin: np.ndarray
    keys: np.ndarray
    xyz: np.ndarray
    owners: np.ndarray
    lo: np.ndarray
    hi: np.ndarray


def _vector(v, name):
    a = np.asarray(v, dtype=np.float64)
    if a.shape != (3,) or not np.isfinite(a).all():
        raise ValueError(f'{name} must be a finite 3-vector')
    return a


class BoundaryConsensus:
    def __init__(self, voxel_m=.04, min_baseline_m=.15, max_surface_gap_m=.035,
                 max_ray_gap_m=.02, cell_purity=.80, min_views=2, vote_fraction=.70,
                 max_captures=128, max_cells_per_capture=32768):
        if (not all(np.isfinite(x) and x > 0 for x in (
                voxel_m, min_baseline_m, max_surface_gap_m, max_ray_gap_m))
            or not .5 < cell_purity <= 1 or not .5 < vote_fraction <= 1
            or int(min_views) != min_views or min_views < 2
            or int(max_captures) != max_captures or max_captures < min_views
            or int(max_cells_per_capture) != max_cells_per_capture or max_cells_per_capture < 1):
            raise ValueError('invalid boundary consensus policy')
        self.voxel_m = voxel_m
        self.min_baseline_m = min_baseline_m
        self.max_surface_gap_m = max_surface_gap_m
        self.max_ray_gap_m = max_ray_gap_m
        self.cell_purity = cell_purity
        self.min_views = int(min_views)
        self.vote_fraction = vote_fraction
        self.max_captures = int(max_captures)
        self.max_cells_per_capture = int(max_cells_per_capture)
        self._views = OrderedDict()
        self._evictions = self._thinnings = 0

    def _inputs(self, camera_origin, points_world, labels, camera_forward):
        origin = _vector(camera_origin, 'camera_origin')
        p = np.asarray(points_world, dtype=np.float64)
        o = np.asarray(labels)
        if p.ndim != 2 or p.shape[1] != 3 or o.shape != (len(p),) or o.dtype.kind != 'i':
            raise ValueError('expected Nx3 positions and N signed integer owner codes')
        # Three non-overlapping 21-bit fields in a signed int64. Out-of-envelope
        # points are unobservable, not truncated/wrapped into another voxel.
        valid = np.isfinite(p).all(axis=1) & (np.abs(p) < (2**20 - 1)*self.voxel_m).all(axis=1)
        if camera_forward is not None:
            f = _vector(camera_forward, 'camera_forward')
            if not np.any(f):
                raise ValueError('zero camera_forward')
            with np.errstate(invalid='ignore'):
                valid &= ((p-origin)*f).sum(axis=1) > 0
        return origin, p, o, valid

    def _keys(self, p):
        g = np.floor(p / self.voxel_m).astype(np.int64) + (1 << 20)
        return (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]

    def observe(self, capture_id, rover_id, camera_origin, points_world, labels, camera_forward=None):
        """Insert/replace one capture. Repeated pixels are one per-view cell vote."""
        origin, p, o, valid = self._inputs(camera_origin, points_world, labels, camera_forward)
        p = p[valid]
        o = o[valid]
        keys = self._keys(p)
        if len(keys):
            order = np.lexsort((o, keys))
            keys, o, p = keys[order], o[order], p[order]
            pair = np.r_[0, np.flatnonzero((np.diff(keys) != 0) | (o[1:] != o[:-1]))+1]
            n = np.diff(np.r_[pair, len(keys)])
            ks, os = keys[pair], o[pair]
            cell = np.r_[0, np.flatnonzero(ks[1:] != ks[:-1])+1]
            total = np.repeat(np.add.reduceat(n, cell), np.diff(np.r_[cell, len(n)]))
            # Unknowns participate in total support, but never own the voxel.
            keep = (os != 0) & (n >= self.cell_purity*total)
            xyz = np.add.reduceat(p, pair, axis=0)[keep] / n[keep, None]
            keys, owners = ks[keep], os[keep].astype(np.int64, copy=False)
        else:
            xyz, owners = p, o.astype(np.int64, copy=False)
        if len(keys) > self.max_cells_per_capture:
            # Uniform deterministic thinning; never retain just one map corner.
            take = np.linspace(0, len(keys)-1, self.max_cells_per_capture, dtype=np.int64)
            keys, owners, xyz = keys[take], owners[take], xyz[take]
            self._thinnings += 1
        self.forget(capture_id)
        if len(keys):
            self._views[capture_id] = _View(rover_id, origin.copy(), keys, xyz, owners,
                                            xyz.min(axis=0), xyz.max(axis=0))
            if len(self._views) > self.max_captures:
                self._views.popitem(last=False)
                self._evictions += 1

    def forget(self, capture_id):
        return self._views.pop(capture_id, None) is not None

    def stats(self):
        return dict(captures=len(self._views), cells=sum(len(v.keys) for v in self._views.values()),
                    evicted_captures=self._evictions, thinned_captures=self._thinnings)

    def refine(self, capture_id, rover_id, camera_origin, points_world, labels, camera_forward=None):
        """Return (integer labels, reason strings); the queried capture cannot vote."""
        return self._query(capture_id, rover_id, camera_origin, points_world, labels,
                           camera_forward, inspect=False)

    def inspect(self, capture_id, rover_id, camera_origin, points_world, labels, camera_forward=None):
        """Per-point counts for the same ballot. Pass an ROI for cheap diagnosis.

        Raw counts are distinct measured captures passing the cell/surface/ray
        checks; independent counts additionally remove repeated viewpoints.
        Unowned and nonshared queries have all zeros (no refinement attempted).
        """
        return self._query(capture_id, rover_id, camera_origin, points_world, labels,
                           camera_forward, inspect=True)

    _audit_fields = ('raw_support', 'raw_peer_shared_opposition', 'raw_own_shared_opposition',
                     'raw_own_local_opposition', 'raw_ignored_peer_local',
                     'independent_support', 'independent_best_opposition', 'independent_total')

    def _query(self, capture_id, rover_id, camera_origin, points_world, labels, camera_forward, inspect):
        _, p, o, valid = self._inputs(camera_origin, points_world, labels, camera_forward)
        if inspect:
            counts = {k: np.zeros(len(o), dtype=np.int32) for k in self._audit_fields}
        else:
            out = o.copy()
            why = np.full(len(o), 'kept', dtype='U8')
        idx = np.flatnonzero(valid & (o > 0))
        # Dense camera rasters can contain >500k points. Scratch ballot size
        # is bounded independently of the number of pixels in the query.
        views = sorted(self._views.items(), key=lambda pair: (
            *pair[1].origin, str(pair[1].rover), str(pair[0])))
        for start in range(0, len(idx), 8192):
            tile = idx[start:start+8192]
            audit = ({k: np.zeros(len(tile), dtype=np.int32) for k in self._audit_fields}
                     if inspect else None)
            changed = tile[self._conflicts(capture_id, rover_id, p[tile], o[tile], views, audit)]
            if inspect:
                for k in counts:
                    counts[k][tile] = audit[k]
            else:
                out[changed] = 0
                why[changed] = 'conflict'
        return counts if inspect else (out, why)

    def _conflicts(self, capture_id, rover_id, q, candidate, views, audit):
        keys = self._keys(q)
        ext = self.max_surface_gap_m
        lo, hi = q.min(axis=0)-ext, q.max(axis=0)+ext
        votes, origins = [], []
        for fid, view in views:
            if fid == capture_id or np.any(view.lo > hi) or np.any(view.hi < lo):
                continue
            look = np.minimum(np.searchsorted(view.keys, keys), len(view.keys)-1)
            v = np.flatnonzero(view.keys[look] == keys)
            if not len(v):
                continue
            k = look[v]
            dist = view.xyz[k] - q[v]
            ray = view.xyz[k] - view.origin
            ray_len = np.linalg.norm(ray, axis=1)
            usable = ((np.einsum('ij,ij->i', dist, dist) <= ext*ext)
                      & (ray_len > 1.e-6)
                      & (np.abs(np.einsum('ij,ij->i', ray, dist)) <= self.max_ray_gap_m*ray_len))
            if audit is not None:
                where, who = v[usable], view.owners[k[usable]]
                differs = who != candidate[where]
                own = view.rover == rover_id
                audit['raw_support'][where[~differs]] += 1
                audit['raw_own_shared_opposition' if own else 'raw_peer_shared_opposition'][
                    where[differs & (who > 0)]] += 1
                audit['raw_own_local_opposition' if own else 'raw_ignored_peer_local'][
                    where[who < 0]] += 1
            if view.rover != rover_id:
                usable &= view.owners[k] > 0
            if not usable.any():
                continue
            vote = np.zeros(len(q), dtype=np.int64)
            vote[v[usable]] = view.owners[k[usable]]
            # One vote per physical vantage AND owner. Even two different
            # robots parked together cannot repeatedly outvote a moved camera.
            # Greedy independent set in deterministic geometric order. Only
            # already counted viewpoints can suppress a neighbor: a chain of
            # near-duplicate frames must not suppress its far end.
            for j, previous in enumerate(origins):
                if np.linalg.norm(previous-view.origin) < self.min_baseline_m:
                    vote[votes[j] == vote] = 0
            if not vote.any():
                continue
            votes.append(vote)
            origins.append(view.origin)
        if not votes or (len(votes) < self.min_views and audit is None):
            return np.empty(0, dtype=np.intp)
        ballot = np.stack(votes)
        total = (ballot != 0).sum(axis=0)
        if audit is not None:
            audit['independent_support'][:] = (ballot == candidate).sum(axis=0)
            audit['independent_total'][:] = total
        # Use the same specific alternative across views. In particular, a
        # collection of unrelated one-off local IDs cannot jointly erase a peer.
        contested = np.any((ballot != 0) & (ballot != candidate), axis=0)
        if audit is None:
            contested &= total >= self.min_views
        which = np.flatnonzero(contested)
        if len(which):
            sorted_votes = np.sort(ballot[:, which], axis=0)
            run = np.zeros(len(which), dtype=np.int32)
            veto = np.zeros(len(which), dtype=bool)
            prev = np.zeros(len(which), dtype=np.int64)
            for row in sorted_votes:
                run = np.where(row == prev, run+1, 1)
                alternative = (row != 0) & (row != candidate[which])
                if audit is not None:
                    audit['independent_best_opposition'][which] = np.maximum(
                        audit['independent_best_opposition'][which], np.where(alternative, run, 0))
                veto |= (alternative & (run >= self.min_views)
                         & (run >= self.vote_fraction*total[which]))
                prev = row
            return which[veto]
        return which

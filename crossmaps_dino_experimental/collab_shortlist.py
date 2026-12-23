"""Retrieval-only cascade for growing, append-only peer libraries.

The receiver already holds both summaries. The shortlist bounds graph work,
NOT the bytes to send or the linear cost of scanning whole-image vectors.
"""
import numpy as np

from collab_object_retrieval import ObjectIndex, _decode
from collab_retrieval_exchange import _GlobalIndex


class Shortlist:
    """One immutable session per library. Group vectors by encoder and width."""
    def __init__(self):
        self._objects = ObjectIndex()
        self._features = {}
        self._groups = {}

    def add_encoded(self, global_wire, graph_wire):
        packet = _GlobalIndex()
        key = packet.add_encoded(global_wire)
        space, desc = packet.features[key]
        _, fid, encoder, _ = _decode(graph_wire)
        if key != fid or space != encoder or key in self._features:
            raise ValueError('Mismatched or repeated summary')
        self._objects.add_encoded(graph_wire)
        group = space, desc.size
        value = desc.astype(np.float32)
        norm = np.linalg.norm(value)
        if not (np.isfinite(norm) and norm > 0):
            self._features[key] = (group, None)
            return key
        if group not in self._groups:
            self._groups[group] = ([], np.empty((32, desc.size), np.float32))
        keys, rows = self._groups[group]
        if len(keys) == len(rows):
            rows = np.concatenate((rows, np.empty_like(rows)))
            self._groups[group] = (keys, rows)
        unit = value / norm
        rows[len(keys)] = unit
        keys.append(key)
        self._features[key] = (group, unit)
        return key

    def rank_global(self, qid, peer):
        group, unit = self._features[qid]
        if (unit is None or group not in peer._groups
                or self._objects._source[0] == peer._objects._source[0]):
            return []
        keys, rows = peer._groups[group]
        scores = rows[:len(keys)] @ unit
        return sorted(zip(keys, scores.tolist()), key=lambda pair: (-pair[1], pair[0]))

    def rank(self, qid, peer, limit=16):
        """Rerank only the shortlist, falling back to image order without votes.

        Restrict prototype pooling and cue frequency on the peer side to
        shortlisted frames. Local query tracks can still use their full past.
        """
        if limit < 1:
            raise ValueError('Shortlist size must be positive')
        candidates = self.rank_global(qid, peer)[:limit]
        subset = ObjectIndex()
        for key, _ in candidates:
            subset.add_encoded(peer._objects.encode(key))
        voted = self._objects.rank(qid, subset, 'graph')
        found = {key for key, _ in voted}
        return voted + [(key, 0.) for key, _ in candidates if key not in found]

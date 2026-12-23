"""Independent patch nominations for the same fixed-size graph shortlist."""
from collections import defaultdict

import numpy as np

from collab_object_retrieval import ObjectIndex
from collab_shortlist import Shortlist


def _patches(bank, key):
    space, rows, _ = bank._frames[key]
    # Highest-quality measured DINO patch per local track, no teacher IDs.
    seen = set()
    grouped = defaultdict(list)
    for row in rows:
        if row.dino is not None and row.track not in seen:
            grouped[space, len(row.dino)].append(row)
            seen.add(row.track)
    return grouped


class _Postings:
    def __init__(self, width):
        self.features = np.empty((128, width), np.float32)
        self.starts = []
        self.keys = []
        self.count = 0

    def append(self, key, patches):
        end = self.count + len(patches)
        if end > len(self.features):
            self.features = np.concatenate((self.features, np.empty_like(self.features)))
        self.starts.append(self.count)
        self.keys.append(key)
        self.features[self.count:end] = [p.dino for p in patches]
        self.count = end

    def votes(self, patches):
        query = np.stack([p.dino for p in patches])
        sim = query @ self.features[:self.count].T
        best = np.maximum.reduceat(sim, self.starts, axis=1)
        # Reward distinctive observations instead of giving a ubiquitous
        # texture a vote for every location. Use only received peer views.
        background = np.maximum(.55, np.median(best, axis=1, keepdims=True))
        contrast = np.maximum(0., best - background)
        weight = np.asarray([p.quality for p in patches], dtype=np.float32)
        return zip(self.keys, (weight @ (contrast ** 2)).tolist())


class DualShortlist(Shortlist):
    """Split the nomination budget; the final ranker is the same graph."""
    def __init__(self):
        super().__init__()
        self._postings = {}

    def add_encoded(self, global_wire, graph_wire):
        key = super().add_encoded(global_wire, graph_wire)
        for group, patches in _patches(self._objects, key).items():
            if group not in self._postings:
                self._postings[group] = _Postings(group[1])
            self._postings[group].append(key, patches)
        return key

    def rank(self, qid, peer, limit=16):
        if limit < 1:
            raise ValueError('Shortlist size must be positive')
        whole = self.rank_global(qid, peer)
        if not peer._objects._source or self._objects._source[0] == peer._objects._source[0]:
            return []
        votes = defaultdict(float)
        for group, patches in _patches(self._objects, qid).items():
            if group in peer._postings:
                for key, value in peer._postings[group].votes(patches):
                    if value > 0:
                        votes[key] += value
        chosen = dict(whole[:(limit+1)//2])
        for key in sorted(votes, key=lambda k: (-votes[k], k)):
            if len(chosen) == limit:
                break
            chosen.setdefault(key, 0.)
        for key, value in whole:
            if len(chosen) == limit:
                break
            chosen.setdefault(key, value)
        subset = ObjectIndex()
        for key in chosen:
            subset.add_encoded(peer._objects.encode(key))
        voted = self._objects.rank(qid, subset, 'graph')
        found = {key for key, _ in voted}
        return voted + [(key, 0.) for key in chosen if key not in found]

"""Opt-in proposal policies. Only the backend's RGB-D checks can make edges."""
from collections import defaultdict

import numpy as np

from collab_retrieval import cue_strength, pair_key

RESEARCH_MODES = ('content', 'global', 'segments', 'objects', 'graph',
                  'hybrid', 'hybrid-diverse', 'hybrid-discriminate')


def ordered(scores):
    return sorted(scores.items(), key=lambda row: (-row[1], row[0]))


def fuse(content, graph):
    """Reciprocal ranks avoid interpreting unequal descriptor scales as probabilities."""
    if not graph:
        return content
    scores = defaultdict(float)
    for ranking in (content, graph):
        for i, (fid, _) in enumerate(ranking):
            scores[fid] += 1. / (2 + i)
    return ordered(scores)


def history(backend, source, peer):
    for edge in backend.constraints.values():
        if edge['kind'] != 'loop' or edge['state'] == 'rejected' or edge.get('operator_decision') == 'reject':
            continue
        a, b = edge['source_session'], edge['target_session']
        if {a,b} != {source,peer}:
            continue
        q, t = (backend.keyframes[edge[k]] for k in ('source_frame','target_frame'))
        pose = edge['T_targetlocal_sourcelocal']
        yield (q,t,pose) if a == source else (t,q,np.linalg.inv(pose))


class AlignmentPolicy:
    def __init__(self):
        self.banks = {}
        self.indexed = set()

    def _index(self, backend):
        # Reconstruct the ephemeral index on replay, never load shared identities.
        from collab_object_retrieval import ObjectIndex
        live = set(backend.robots.values())
        for bank in list(self.banks):
            if bank[0] not in live:
                del self.banks[bank]
        for fid, f in backend.keyframes.items():
            if f['source_id'] not in live or fid in self.indexed:
                continue
            key = f['source_id'], f['feature_space_id']
            if key not in self.banks:
                self.banks[key] = ObjectIndex()
            self.banks[key].add(f)
            self.indexed.add(fid)

    def rank(self, backend, q, mode):
        current = set(backend.robots.values())
        if q['source_id'] not in current:
            return []
        pool = {fid:f for fid,f in backend.keyframes.items()
                if f['source_id'] in current and f['robot_id'] != q['robot_id']
                and f['feature_space_id'] == q['feature_space_id']
                and pair_key(fid,q['id']) not in backend.verification_schedule.checked}
        if mode == 'global':
            from collab_backend import cosine
            scores = {fid:cosine(q.get('global_descriptor'), f.get('global_descriptor')) for fid,f in pool.items()}
            return ordered({k:v for k,v in scores.items() if v is not None})
        if mode == 'content' or mode.startswith('hybrid'):
            scores = {fid:backend._scores(q, f) for fid,f in pool.items()}
            content = ordered({k:cue_strength(v) for k,v in scores.items() if v})
            if mode == 'content':
                return content
        self._index(backend)
        bank = self.banks[q['source_id'], q['feature_space_id']]
        kind = 'graph' if mode.startswith('hybrid') else mode
        votes = {}
        for peer_id in {t['source_id'] for t in pool.values()}:
            peer = self.banks[peer_id, q['feature_space_id']]
            votes.update((k,s) for k,s in bank.rank(q['id'],peer,kind) if k in pool)
        ranking = ordered(votes)
        return fuse(content, ranking) if mode.startswith('hybrid') else ranking

    def nominate(self, backend, query, mode, budget):
        ranked = self.rank(backend, query, mode)
        selected = ranked[:budget]
        if len(selected) >= 2 and mode in ('hybrid-diverse','hybrid-discriminate'):
            from collab_discriminating_views import select_pair
            # Keep the lead for discovery; replace only the second slot.
            peer = backend.keyframes[selected[1][0]]['source_id']
            candidates = [(backend.keyframes[k],s) for k,s in ranked[1:]
                          if backend.keyframes[k]['source_id'] == peer]
            prior = list(history(backend, query['source_id'], peer))
            choice = select_pair(query, candidates, prior, mode.split('-')[1])
            selected = [selected[0]] + ([(choice,dict(ranked)[choice])] if choice else [])
            selected += [row for row in ranked[1:] if row[0] != choice][:budget-2] if choice else ranked[2:budget]
        return ranked, selected

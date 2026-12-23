"""Receiver-local second view search for a constrained RGB-D link.

Scheduling never gets access to the other peer's frames, truth or results.
Only the local verifier may expose a pose, after a delivered pair is checked.
"""
import numpy as np

from collab_witness_search import rank_witnesses


class LocalChecks:
    """Sparse submaps for native first promotion; no consensus or global solve."""
    def __init__(self, backend=None):
        if backend is None:
            from collab_backend import Backend
            backend = Backend(dict(shadow_mode=False))
        self.backend = backend
        self.first = None
        self.seeds = []

    def _index(self, f, space):
        b = self.backend
        k = f['id']
        if k not in b.keyframes:
            row = dict(f, feature_space_id=space, surfaces=[], submap_id=k)
            b._cache_features(row)
            b.robots[row['robot_id']] = row['source_id']
            b.keyframes[k] = row
            b.submaps[k] = dict(id=k,source_id=row['source_id'],
                                T_local_submap=row['T_local_camera'],aligned=False)
        return b.keyframes[k]


    def measure(self, now, query, delivered):
        """Check unseeded. First promotion is terminal for this experiment."""
        if self.first is not None:
            return
        b = self.backend
        q = self._index(query,query['feature_space_id'])
        t = self._index(delivered,query['feature_space_id'])
        card = b._proposal(q,t,{'wire':1.},'wire')
        if not b._check_candidate(card,'wire'):
            raise ValueError('Duplicate or invalid local check')
        if not card['verification']['ok']:
            return
        edge = b.constraints[card['id']]
        self.seeds.append((q,t,edge['T_targetlocal_sourcelocal']))
        active = [(e['source_frame'],e['target_frame']) for e in b.constraints.values() if e['active']]
        if active:
            self.first = (now,active)

    def candidates(self, frames, seed, adjacent=False):
        """Predict support on a received image, NOT a pose for the solver."""
        src,tgt,relation = seed
        b = self.backend
        local = [self._index(f,src['feature_space_id']) for f in frames
                 if f['source_id']==src['source_id'] and f['feature_space_id']==src['feature_space_id']]
        distinct = [f for f in local if b._distinct_views(src,f)]
        if adjacent:
            # Cheap control: two nearest distinct local poses, no projection.
            # One radian of change counts as one metre of travel.
            from collab_geometry import pose_delta
            distances = [(sum(pose_delta(src['T_local_camera'],f['T_local_camera'])),f['id'],f)
                         for f in distinct]
            return [(f,1./(1.+d)) for d,_,f in sorted(distances)[:2]]
        return rank_witnesses(tgt, distinct, np.linalg.inv(relation),
                              target_source_id=src['source_id'])


class SecondView:
    """Budget belongs to the original local query, including late nominations."""
    def __init__(self, checks, budget, policy):
        self.checks = checks
        self.budget = budget
        self.request = policy=='witness'
        self.adjacent = policy=='adjacent'
        self.rows = {}
        self.views = {}
        self.ranks = {}
        self.fetched = set()
        self.audits = []

    def remember(self, frame, row, ranking):
        q = frame['id']
        self.views[q] = frame
        self.rows[q] = row
        # Freeze the shortlist at original query time; no later remote state.
        self.ranks[q] = tuple(t for t,_ in ranking[:6])

    def available(self, q, t):
        jobs = self.rows[q]['targets']
        return len(jobs)<self.budget and t not in jobs

    def nominate(self, now, cache, pending, submit):
        """At most two local proposals and one new download per event."""
        if self.checks.first or not self.checks.seeds or not self.budget:
            return
        jobs = []
        downloads = []
        for seed in self.checks.seeds[-4:]:
            a,b,_ = seed
            target = b['id']
            views = [f for q,f in self.views.items() if q!=a['id'] and
                     (self.available(q,target) or target in self.rows[q]['targets'])]
            for f,score in self.checks.candidates(views,seed,self.adjacent):
                q = f['id']
                if self.available(q,target):
                    jobs.append((-score,q,target))
                if self.request and not pending and target not in self.fetched:
                    for rank,t in enumerate(self.ranks[q]):
                        if t not in cache and self.available(q,t):
                            downloads.append((-score/(1+rank),q,t,target))
                            break
        for neg,q,t in sorted(set(jobs))[:2]:
            if self.checks.first:
                return
            if self.available(q,t):
                self.audits.append(dict(time_s=now,query=q,target=t,action='reuse',support=-neg))
                submit(now,self.rows[q],t,'witness_cache')
        if self.checks.first or pending:
            return
        for neg,q,t,seed in sorted(downloads):
            if self.available(q,t):
                self.audits.append(dict(time_s=now,query=q,target=t,action='fetch',priority=-neg))
                self.fetched.add(seed)
                submit(now,self.rows[q],t,'witness_request')
                break

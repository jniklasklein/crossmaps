"""Causal multi-view extension of the post-fit scene conflict graph.

Offline coordinator treatment: no loop approval here. Both local archives
are available only through the later receipt of the pair. Camera motion in
each archive is measured locally; no optimized poses or shared tracks.
"""
import numpy as np

from collab_scene_context import _nodes, assess as pair_check

RADIUS_M = 4.
MAX_PAIRS = 5


class History:
    def __init__(self, views):
        self.views = {v['id']:v for v in views}
        if len(views)!=len(self.views):
            raise ValueError('Duplicate keyframe')
        self.order = {k:i for i,k in enumerate(self.views)}
        self.nodes = {}
        self.features = {}

    def _local(self, key):
        if key not in self.nodes:
            self.nodes[key] = list(_nodes(self.views[key]))
        return self.nodes[key]

    def _neighborhood(self, key, end):
        origin = self.views[key]
        here = origin['T_local_camera'][:3,3]
        rows = []
        for i,(k,f) in enumerate(self.views.items()):
            if i>end:
                break
            if (f['robot_id']!=origin['robot_id'] or f['source_id']!=origin['source_id']):
                continue
            pose = f['T_local_camera']
            if np.linalg.norm(pose[:3,3]-here)<=RADIUS_M:
                rows.append((k,pose))
        return rows

    def _select(self, q, t, relation, end):
        # Nearby cameras with similar viewing direction under this hypothesis.
        # No image rank, future observations, labels or room membership.
        a = self._neighborhood(q,end)
        b = self._neighborhood(t,end)
        poses = np.stack([m for _,m in b])
        keys = [k for k,_ in b]
        counts = np.asarray([len(self._local(k)) for k in keys])
        ranked = []
        for i,m in a:
            pose = relation @ m
            distances = np.linalg.norm(poses[:,:3,3]-pose[:3,3],axis=1)
            angles = poses[:,:3,2] @ pose[:3,2]
            # Limit sensitivity to accumulated odometry by requiring nearby views.
            weight = np.minimum(counts + len(self._local(i)),24)
            score = (4 + weight)*angles/(.8 + distances)
            for j in np.flatnonzero((angles>=.5)&(distances<=2.)&(weight>=2)):
                if (i,keys[j])!=(q,t):
                    ranked.append((float(score[j]),i,keys[j],np.linalg.inv(poses[j]) @ pose))
        ranked.sort(key=lambda row:-row[0])
        used = set()
        for _,i,j,pose in ranked:
            if i in used or j in used:
                continue
            yield i,j,pose
            used.update((i,j))
            if len(used)>=2*MAX_PAIRS:
                break

    def _edge(self, i, j, pose):
        # A visible edge has two separated, independently owned landmarks.
        # Patch centers and DINO vectors are compared at the hypothesized pose.
        def landmarks(k):
            # Match the same admission policy as the conflict detector.
            for patch in self.views[k]['surfaces']:
                vec = patch.get('dino')
                if vec is None:
                    continue
                node = next(_nodes(dict(surfaces=[patch])),None)
                if node is None:
                    continue
                norm = np.linalg.norm(vec)
                if norm > 0 and np.isfinite(norm):
                    yield node.center,patch.get('entity_id'),vec/norm
        def bank(k):
            if k not in self.features:
                self.features[k] = list(landmarks(k))
            return self.features[k]
        left, right = bank(i), bank(j)
        if min(len(left),len(right))<2:
            return False
        a, owner_a, va = zip(*left)
        b, owner_b, vb = zip(*right)
        a = np.stack(a) @ pose[:3,:3].T + pose[:3,3]
        b = np.stack(b)
        distances = np.linalg.norm(a[:,None]-b[None,:],axis=2)
        similarity = np.stack(va) @ np.stack(vb).T
        x,y = np.where((distances<=.2)&(similarity>=.80))
        for k,(u,v) in enumerate(zip(x,y)):
            for s,t in zip(x[k+1:],y[k+1:]):
                if u==s or v==t:
                    continue
                if ((owner_a[u] is not None and owner_a[u]==owner_a[s]) or
                    (owner_b[v] is not None and owner_b[v]==owner_b[t])):
                    continue
                da = np.linalg.norm(a[u]-a[s])
                db = np.linalg.norm(b[v]-b[t])
                if min(da,db)>=.5 and abs(da-db)<=.18:
                    return True
        return False

    def _contradiction(self,i,j,pose):
        test = pair_check(self.views[i],self.views[j],pose)
        return test['veto']

    def assess(self,q,t,T_target_source):
        a,b = self.views[q], self.views[t]
        if a['robot_id']==b['robot_id']:
            raise ValueError('Expected independent rovers')
        end = max(self.order[q],self.order[t])
        relation = b['T_local_camera'] @ T_target_source @ np.linalg.inv(a['T_local_camera'])
        base = pair_check(a,b,T_target_source)
        veto = base['veto']
        supported = self._edge(q,t,T_target_source)
        extra = 0
        # Do not let contradictory fragments accumulate across different
        # candidate pairs. Require the complete spatial test in one view pair.
        if not veto:
            for i,j,pose in self._select(q,t,relation,end):
                extra += 1
                if self._contradiction(i,j,pose):
                    veto = True
                    break
                supported = supported or self._edge(i,j,pose)
        return dict(pair_veto=base['veto'], veto=veto, abstain=not veto and not supported,
                    extra=extra, supported=supported, pair_tested=base['tested'])


class MajorityHistory(History):
    """Propagated poses are less certain; only transfer widespread conflicts.

    A few misplaced boundaries can contradict even several distant landmarks.
    Require a strict majority of testable patches in the same context pair
    in addition to the conflict graph. Never relax the direct pair veto.
    """
    def _contradiction(self,i,j,pose):
        test = pair_check(self.views[i],self.views[j],pose)
        return test['veto'] and 2*test['conflicts'] > test['tested']

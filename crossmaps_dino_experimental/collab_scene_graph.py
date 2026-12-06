"""A reversible scene graph of measured instance hypotheses, not semantic labels.

No simulator, ROS, RGB classifier or persistence dependency. A source member
is immutable. Nodes and relations are a view of *this revision's* retained
captures, memberships and local equivalence evidence. Unseen is not absent.
"""
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

from collab_backend import identifier


MAX_RELATION_OWNERS = 40  # per capture; all measured node observations still count
MAX_EDGES = 4096
MAX_WITNESSES = 8


class _WitnessSample:
    """Keep evidence from the beginning and end, and from both observers.

    Earliest-eight alone silently hides the second robot if it arrives late.
    Counts are always exact; only the list of exported witness IDs is sampled.
    """
    def __init__(self):
        self.sources = {}

    def add(self, robot, fid):
        if robot not in self.sources:
            self.sources[robot] = []
        bank = self.sources[robot]
        if len(bank) == MAX_WITNESSES:
            del bank[MAX_WITNESSES//2]
        bank.append(fid)

    def ids(self):
        choices = []
        for _, bank in sorted(self.sources.items()):
            early, late = bank[:MAX_WITNESSES//2], bank[-(MAX_WITNESSES//2):]
            order = []
            for i in range(max(len(early),len(late))):
                if i < len(early): order.append(early[i])
                if i < len(late): order.append(late[-i-1])
            choices.append(list(dict.fromkeys(order)))
        return [row[i] for i in range(MAX_WITNESSES) for row in choices if i < len(row)][:MAX_WITNESSES]


def source_member(robot, session, local):
    return dict(id=identifier('entity', robot, session, local),
                robot_id=robot, session_id=session, local_id=local)


def _support(surface):
    raw = surface.get('entity_id')
    if raw is None or str(raw) == '':
        return None
    points = np.asarray(surface.get('points_camera', ()))
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 3:
        return None
    n = int(np.count_nonzero(np.isfinite(points).all(axis=1) & (points[:, 2] > 0)))
    return (str(raw), n) if n >= 3 else None


def attach_scene_geometry(graph, frames, world_poses):
    """Add metric surface summaries to an exported graph, never to the matcher.

    Measured envelopes are NOT object bounding boxes. Each capture has one
    vote for the center so a single dense mask does not dominate the estimate.
    World poses must be the current confirmed, optimized pose of EACH capture.
    """
    records = {f['id']:f for f in frames}
    owners = {(m['robot_id'],m['session_id'],m['local_id']):n['id']
              for n in graph['nodes'] for m in n['members']}
    bank = {}
    for capture in graph['captures']:
        frame = records[capture['id']]
        robot, session = frame['robot_id'],frame['session_id']
        per_node = defaultdict(list)
        for s in frame.get('surfaces', ()):
            if s.get('entity_id') is None:
                continue
            gid = owners.get((robot,session,str(s['entity_id'])))
            if gid is None:
                continue
            p = np.asarray(s.get('points_camera', ()))
            if p.ndim == 2 and p.shape[1]==3:
                valid = p[np.isfinite(p).all(axis=1) & (p[:,2]>0)]
                if len(valid)>=3:
                    per_node[gid].append(valid)
        for gid, chunks in per_node.items():
            points = np.concatenate(chunks)
            for space, pose in ((('local',robot,session),frame.get('T_local_camera')),
                                (('confirmed_world',),world_poses.get(capture['id']))):
                if pose is None:
                    continue
                T=np.asarray(pose)
                if T.shape!=(4,4) or not np.isfinite(T).all():
                    continue
                xyz = points @ T[:3,:3].T + T[:3,3]
                lo,hi,mean = xyz.min(axis=0),xyz.max(axis=0),xyz.mean(axis=0)
                key=(gid,space)
                if key not in bank:
                    bank[key]=(lo,hi,mean,1)
                else:
                    l,h,c,n=bank[key]
                    bank[key]=(np.minimum(l,lo),np.maximum(h,hi),c+mean,n+1)
    nodes = {n['id']:n for n in graph['nodes']}
    for (gid,space),(lo,hi,means,n) in sorted(bank.items()):
        geo=dict(frame=space[0],units='m',captures=n,measured_min=lo.tolist(),measured_max=hi.tolist(),
                 mean_observed_center=(means/n).tolist())
        if len(space)>1:
            geo.update(robot_id=space[1],session_id=space[2])
        nodes[gid].setdefault('measured_geometry',[]).append(geo)
    return graph


def _components(pairs):
    neighbors = defaultdict(set)
    for a, b in pairs:
        neighbors[a].add(b)
        neighbors[b].add(a)
    while neighbors:
        todo = [next(iter(neighbors))]
        component = set()
        while todo:
            uid = todo.pop()
            if uid not in component:
                component.add(uid)
                todo.extend(neighbors.pop(uid, ()) or ())
        yield component


def resolve_nodes(members, shared_groups, registry, equivalences, *, blocked_links=(), extend_shared=True):
    """Assign effective graph IDs. Each cross-source seed is an effective native group.

    Reversible local equivalences must be pairwise proven (a chain alone is not
    enough). A local repair cannot adjudicate competing cross-source groups
    or override an explicit operator rejection. No relation is an ID vote.
    """
    key = lambda u: (registry.get(u, {}).get('order', float('inf')), u)
    owned = {u: registry.get(u, {}).get('id', identifier('global_entity', u)) for u in members}
    direct, pending, exclusions = {}, [], set(blocked_links)
    candidates = []
    for group in shared_groups:
        group_ids = [m['id'] for m in group.get('members', ()) if 'id' in m]
        if len(group_ids) < 2 or not all(u in members for u in group_ids):
            continue
        if len({members[u]['robot_id'] for u in group_ids}) != len(group_ids):
            continue
        if group.get('aligned') is False or not group.get('id'):
            continue
        candidates.append((group['id'], group_ids))
    roles = Counter(u for _, us in candidates for u in us)
    names = Counter(g for g, _ in candidates)
    for gid, us in candidates:
        if names[gid] == 1 and all(roles[u] == 1 for u in us):
            direct.update(dict.fromkeys(us, gid))
    pairs = {}
    for row in equivalences:
        ids = row.get('local_ids', ())
        if (len(ids) != 2 or ids[0] == ids[1] or row.get('canonical_local_id') not in ids
                or len(row.get('witnesses', ())) < 2):
            continue
        robot, session = row.get('robot_id'), row.get('session_id')
        us = tuple(sorted(identifier('entity', robot, session, str(i)) for i in ids))
        if all(u in members for u in us):
            pairs[us] = row

    # First determine all eligible local components, then check vetoes on the
    # combined proposed roster (including aliases on opposite rovers).
    target = {**owned, **direct}
    adopted = []
    for component in _components(pairs):
        us = sorted(component)
        rows = [pairs[p] for p in combinations(us, 2) if p in pairs]
        gids = {direct[u] for u in us if u in direct}
        reason = ('incomplete_pairwise_evidence' if len(rows) != len(us)*(len(us)-1)//2
                  else 'competing_shared_ids' if len(gids) > 1
                  else 'automatic_sharing_off' if gids and not extend_shared else None)
        if reason:
            pending.append(dict(members=us, reason=reason))
            continue
        if gids:
            gid = next(iter(gids))
        else:
            # A two-way source proof can nominate its earlier existing track.
            # For larger cliques use the established creation order.
            rep = rows[0].get('canonical_local_id') if len(rows) == 1 else None
            oldest = next((u for u in us if members[u]['local_id'] == rep), min(us, key=key))
            gid = owned[oldest]
        adopted.append((gid, us, rows))
        target.update(dict.fromkeys(us, gid))
    if exclusions:
        proposed = defaultdict(list)
        for u, gid in target.items():
            proposed[gid].append(u)
        vetoed = {g for g, us in proposed.items() if any(
            identifier('entity_link', *sorted((a, b))) in exclusions for a, b in combinations(us, 2))}
    else:
        vetoed = set()
    applied = []
    for gid, us, rows in adopted:
        if gid in vetoed:
            pending.append(dict(members=us, reason='operator_exclusion'))
            for u in us:
                target[u] = direct.get(u, owned[u])
        else:
            applied.extend(rows)
    return target, direct, applied, pending


def build_scene_graph(frames, active_sessions, shared_groups, entity_registry=None, *,
                      local_equivalences=(), revision=0, generation=None, blocked_links=(), extend_shared=True):
    """Build a snapshot from active source sessions and effective native memberships.

    A witness is a retained capture, NOT a tracker tick, duplicated segment,
    or point count. Two witnesses need not mean two viewpoints. Only directly
    owned observed geometry contributes; inferred or merely predicted owners
    do not get manufactured node sightings.
    """
    members, seen, captures, capture_index = {}, set(), [], []
    clipped = 0
    for frame in sorted(frames, key=lambda f: (int(f['stamp_ns']), str(f['id']))):
        r, s = frame['robot_id'], frame['session_id']
        if not s or active_sessions.get(r) != s:
            continue
        stamp, fid = int(frame['stamp_ns']), str(frame['id'])
        if (r, s, stamp) in seen or fid in seen:
            continue
        seen.update(((r, s, stamp), fid))
        # Decimal string: native nanosecond stamps exceed JavaScript's exact
        # integer range. No copied camera arrays or pixels in the export.
        capture_index.append(dict(id=fid,robot_id=r,session_id=s,stamp_ns=str(stamp)))
        support = Counter()
        for surface in frame.get('surfaces', ()):
            measure = _support(surface)
            if measure is None:
                continue
            eid, count = measure
            member = source_member(r, s, eid)
            members[member['id']] = member
            support[member['id']] += count
        captures.append((fid, r, support))

    active_witnesses = {fid:(r,active_sessions[r]) for fid,r,_ in captures}
    supported = []
    for row in local_equivalences:
        ids = {w.get('frame_id') if isinstance(w,dict) else w for w in row.get('witnesses', ())}
        if (len(ids) >= 2 and all(active_witnesses.get(fid) == (row.get('robot_id'),row.get('session_id'))
                                  for fid in ids)):
            supported.append(row)
    registry = entity_registry or {}
    target, direct, repairs, pending = resolve_nodes(
        members, shared_groups, registry, supported, blocked_links=blocked_links,
        extend_shared=extend_shared)
    source_ids = {u: u for u in members}
    local_pairs = {}
    for row in repairs:
        r, s = row['robot_id'], row['session_id']
        key = tuple(sorted(identifier('entity',r,s,k) for k in row['local_ids']))
        local_pairs[key] = identifier('entity',r,s,row['canonical_local_id'])
    for component in _components(local_pairs):
        representative = (local_pairs[tuple(sorted(component))] if len(component)==2 else
                          min(component, key=lambda u: (registry.get(u,{}).get('order',float('inf')),u)))
        source_ids.update(dict.fromkeys(component,representative))
    nodes = {}
    for uid, gid in sorted(target.items()):
        node = nodes.setdefault(gid, dict(id=gid, members=[], scope='local', capture_count=0, witnesses=[]))
        node['members'].append(dict(members[uid], source_node_id=source_ids[uid], native_shared=uid in direct))
    for node in nodes.values():
        if len({m['robot_id'] for m in node['members']}) >= 2:
            node['scope'] = 'shared'
    counts, candidates, node_witnesses = Counter(), [], defaultdict(_WitnessSample)
    for fid, robot, support in captures:
        visible = Counter()
        for uid, size in support.items():
            visible[target[uid]] += size
        for gid in visible:
            node = nodes[gid]
            node['capture_count'] += 1
            node_witnesses[gid].add(robot, fid)
        if len(visible) > MAX_RELATION_OWNERS:
            clipped += 1
        ranked = sorted(visible, key=lambda g: (-visible[g], g))[:MAX_RELATION_OWNERS]
        ranked = sorted(ranked)
        counts.update(combinations(ranked, 2))
        candidates.append((fid, robot, ranked))
    for gid, sample in node_witnesses.items():
        nodes[gid]['witnesses'] = sample.ids()
    kept = sorted((p for p in counts if counts[p] >= 2), key=lambda p: (-counts[p], p))
    # Thousands of transient one-off pairs do not each need a witness buffer.
    witnesses = {p:_WitnessSample() for p in kept[:MAX_EDGES]}
    for fid, robot, ranked in candidates:
        for p in combinations(ranked, 2):
            if p in witnesses:
                witnesses[p].add(robot, fid)
    edges = [dict(id=identifier('co_observed', a, b), type='co_observed', source=a, target=b,
                  capture_count=counts[a, b], witnesses=witnesses[a, b].ids(), robots=sorted(witnesses[a, b].sources))
             for a, b in kept[:MAX_EDGES]]
    return dict(schema='crossmaps_scene_graph_v1', generation=generation, revision=revision,
                sessions=dict(active_sessions), captures=capture_index, nodes=sorted(nodes.values(), key=lambda n: n['id']),
                edges=edges, local_equivalences=repairs, pending_equivalences=pending,
                coverage=dict(retained_captures=len(captures), measured_members=len(members),
                              shared_nodes=sum(n['scope'] == 'shared' for n in nodes.values()),
                              relation_owner_limit=MAX_RELATION_OWNERS, clipped_captures=clipped,
                              edges_omitted=max(0, len(kept)-len(edges)), witness_sample_limit=MAX_WITNESSES))

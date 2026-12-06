"""Map the current camera's effective local entity IDs to canonical shared IDs.

Read only the live identity graph. Per-rover segmentation, tentative geometry,
offline replay evaluations and historical aliases are not evidence of a current
identity link. This module never relabels source observations or updates maps.
"""

from collections import Counter, defaultdict
import re


# The identity store hashes canonical tuples to 20 lowercase hex digits.
SHARED_ID_PATTERN = re.compile(r"[0-9a-f]{20}")
MAX_VISIBLE_SHARED_IDS = 64


def shared_identity_counts(tables):
    """Counts from the *current camera* mappings, not retained proposal edges.

    More than one measured source ID can resolve to one canonical object.
    A candidate appearing on just one rover is never a shared object.
    """
    by_id = defaultdict(set)
    for robot, mapping in tables.items():
        for local, shared in mapping.items():
            by_id[shared].add((robot,local))
    supported = [members for members in by_id.values() if len({r for r,_ in members})>=2]
    return dict(confirmed_ids=len(supported), source_local_ids=sum(map(len,supported)),
                participating_rovers=len({r for ms in supported for r,_ in ms}))


def _native_shared_camera_ids(snapshot, robot_id, session_id, current_sessions):
    """Return {local entity ID string: full canonical shared entity ID string}.

    snapshot is Backend.snapshot(), not an identity-replay score or a camera
    frame. current_sessions is the adapter/session table at image request time:
    a peer's adapter can restart before the graph sees its first new frame.
    Prefer a local label to a stale, ambiguous or partially supported group.
    """
    if not snapshot or not session_id or current_sessions.get(robot_id) != session_id:
        return {}

    aligned = {(r['robot_id'], r['session_id']) for r in snapshot.get('robots', ())
               if r.get('aligned') is True and r.get('alignment_state') == 'confirmed'
               and r.get('session_id') and current_sessions.get(r.get('robot_id')) == r['session_id']}
    if (robot_id, session_id) not in aligned:
        return {}

    # Some accepted edges are retained while suspended or because a conflicting
    # union was refused. Check both the effective group AND its supporting
    # edges; an accepted flag alone is not an effective association.
    neighbors = defaultdict(set)
    for link in snapshot.get('entity_links', ()):
        if (link.get('state') != 'accepted' or link.get('active') is not True
                or link.get('alignment_valid') is not True or link.get('compatible_current') is not True
                or link.get('reason') == 'same_source_identity_conflict'):
            continue
        ids = link.get('members', ())
        if len(ids) == 2 and ids[0] != ids[1]:
            neighbors[ids[0]].add(ids[1])
            neighbors[ids[1]].add(ids[0])

    candidates = []
    local_owners, member_owners, global_owners = Counter(), Counter(), Counter()
    for g in snapshot.get('global_entities', ()):
        members = g.get('members', ())
        gid = g.get('id')
        if (not isinstance(gid, str) or not gid or g.get('aligned') is not True
                or g.get('confidence') != 'cross_source_linked_hypothesis' or len(members) < 2):
            continue
        local = [(m.get('robot_id'), m.get('session_id'), m.get('local_id')) for m in members]
        mids = {m.get('id') for m in members}
        if (None in mids or len(mids) != len(members) or len({r for r, _, _ in local}) != len(members)
                or any((r, s) not in aligned or not isinstance(e, str) or not e for r, s, e in local)):
            continue
        # Transitive groups are allowed only through current links INSIDE this
        # very group. Never use a conflicting member from some other group.
        reached, todo = set(), [next(iter(mids))]
        while todo:
            member = todo.pop()
            if member not in reached:
                reached.add(member)
                todo.extend((neighbors[member] & mids) - reached)
        if reached != mids:
            continue
        local_owners.update(local)
        member_owners.update(mids)
        global_owners[gid] += 1
        candidates.append((gid, local, mids))

    return {eid: gid for gid, local, mids in candidates
            if global_owners[gid] == 1 and all(local_owners[k] == 1 for k in local)
            and all(member_owners[m] == 1 for m in mids)
            for r, s, eid in local if (r, s) == (robot_id, session_id)}


def effective_groups(snapshot, sessions):
    """Current confirmed groups, including the live adapter session checks."""
    tables = {r: _native_shared_camera_ids(snapshot, r, s, sessions) for r, s in sessions.items()}
    return [g for g in snapshot.get('global_entities', ()) if len(g.get('members', ())) > 1
            and all(tables.get(m.get('robot_id'), {}).get(m.get('local_id')) == g['id']
                    and sessions.get(m.get('robot_id')) == m.get('session_id') for m in g['members'])]


def effective_shared_roster(snapshot, current_sessions):
    """Shared camera/decision-ledger roster; never feed these aliases back as seeds."""
    from collab_scene_graph import resolve_nodes, source_member

    groups = effective_groups(snapshot, current_sessions)
    rows = snapshot.get('scene_local_equivalences', ())
    if not rows or snapshot.get('shadow_mode') or not groups:
        return [dict(id=g['id'], members=g['members']) for g in groups]
    members = {m['id']: m for g in groups for m in g['members']}
    for row in rows:
        r, s = row['robot_id'], row['session_id']
        if current_sessions.get(r) != s:
            continue
        for local in row['local_ids']:
            m = source_member(r, s, local)
            members[m['id']] = m
    ids, direct, _, _ = resolve_nodes(members, groups, {}, rows,
                                     blocked_links=snapshot.get('scene_excluded_links', ()))
    confirmed = set(direct.values())
    result = defaultdict(list)
    for u, m in members.items():
        if ids[u] in confirmed:
            result[ids[u]].append(m)
    return [dict(id=g, members=ms) for g, ms in result.items()]


def shared_camera_ids(snapshot, robot_id, session_id, current_sessions):
    """Project only confirmed groups, optionally via a proven local reobservation."""
    if (not snapshot or not session_id or current_sessions.get(robot_id) != session_id or
            not snapshot.get('scene_local_equivalences') or snapshot.get('shadow_mode')):
        return _native_shared_camera_ids(snapshot, robot_id, session_id, current_sessions)
    return {m['local_id']: g['id'] for g in effective_shared_roster(snapshot, current_sessions)
            for m in g['members'] if m['robot_id'] == robot_id and m['session_id'] == session_id}

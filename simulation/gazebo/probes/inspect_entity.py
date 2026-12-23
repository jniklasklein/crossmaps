"""Retrospective entity inspection. No identity decisions or map writes.

An owner is a partition of one capture, not a global ID. Only full local
part handles may carry an observation across time on the same agent.
"""
from collections import defaultdict

import numpy as np


def _family(tree, stage, part):
    owners = tree['owners'][stage]
    owner = owners[part]
    if owner is None:
        return {part}
    return {p for p, value in owners.items() if value == owner}


def _sample(parts, budget=2400):
    """Bound drawing cost per agent, retaining even small member surfaces."""
    rows = []
    remaining = budget
    for i, points in enumerate(sorted(parts, key=len)):
        n = min(len(points), max(1, remaining // (len(parts)-i)))
        rows.append(points[np.arange(n)*len(points)//n])
        remaining -= n
    return np.concatenate(rows).round(5).tolist()


def _draw(scene, arm, selected, trees, connected):
    points = defaultdict(lambda: defaultdict(list))
    frames = defaultdict(set)
    for i in sorted(selected):
        f, robot = scene.frames[i], scene.index[i]
        pose = np.asarray(scene.pred[arm]['poses'][f['id']]) if connected else f['local']
        for part in scene.parts(i):
            key = part['id']
            if key not in selected[i] or not part['points']:
                continue
            xyz = np.asarray(part['points']) @ pose[:3, :3].T + pose[:3, 3]
            if not np.isfinite(xyz).all():
                raise ValueError('Invalid part placement')
            aux = key in trees(f)['aux']
            points[robot][key, aux].append(xyz)
            frames[robot].add(i)
    groups = []
    for robot, members in sorted(points.items()):
        groups.append(dict(robot=robot, frames=len(frames[robot]),
                           parts=[dict(id=k, aux=aux) for k, aux in sorted(members)],
                           points=_sample([np.concatenate(v) for v in members.values()])))
    return groups


def entity_trace(scene, arm, frame, part, *, memory=False):
    """A local track, its co-members and direct matches in map-supported checks.

    Use the selected arm's grouping stage and true purchase history, not the
    fixed-camera audit, correctness labels, other methods, or CLIP neighbors.
    """
    connected = scene.summary[arm]['connected']
    anchor = scene.index[frame]
    graph = None
    if connected and arm not in ('CL', 'V', 'P', 'U', 'W', 'X'):
        graph = scene.graph_replay(arm)
    stage = next((k for k, v in scene.deferred.items() if arm in (k, v)), None)
    stage = {'I': 'J', 'N': 'O', 'HG': 'O', 'GC': 'O'}.get(stage, stage or 'J')

    def tree(f):
        if scene.trees:
            return scene.trees[f['id']]
        owners = {p['id']: p['owner'] for p in f['parts']}
        return dict(owners={'J': owners}, aux=[k for k,v in owners.items() if str(v).startswith('mask:')])

    if part not in tree(scene.frames[frame])['owners'][stage]:
        raise KeyError('No such part in this capture')
    local = {}
    for i, f in enumerate(scene.frames):
        if scene.index[i] != anchor:
            continue
        row = tree(f)
        if part in row['owners'][stage]:
            local[i] = _family(row, stage, part)

    # At most one inter-agent hop. An auxiliary mask can be displayed but
    # cannot itself supply an inter-agent link. Never union owner labels over time.
    selected = defaultdict(set, local)
    links = []
    if graph is not None:
        for n in graph.ranked:
            event = scene.events[arm][n]
            if event['state'] not in ('confirmed', 'later'):
                continue
            q, t = event['q'], event['t']
            if q not in local and t not in local:
                continue
            src, dst = (q, t) if q in local else (t, q)
            a, b = tree(scene.frames[src]), tree(scene.frames[dst])
            for left, right in graph.ranked_links(event):
                u, v = (left, right) if src == q else (right, left)
                if u not in local[src] or u in a['aux'] or v in b['aux']:
                    continue
                selected[dst].update(_family(b, stage, v))
                links.append(dict(check=n+1, query=dict(robot=scene.index[q], part=left),
                                  peer=dict(robot=scene.index[t], part=right)))
    groups = _draw(scene, arm, selected, tree, connected)
    if not any(group['robot'] == anchor and any(p['id'] == part for p in group['parts'])
               for group in groups):
        raise ValueError('No visible support for the seed')
    result = dict(connected=connected, stage=stage, groups=groups, links=links)
    roster = getattr(scene,'memory' if memory else 'identities',{}).get(arm)
    if roster is not None:
        # A trace can include unconfirmed siblings and several different
        # identities. Never paint the trace itself as a confirmed object.
        entities = []
        handles = {(scene.index[i],p) for i,parts in selected.items() for p in parts}
        for obj in roster if connected else ():
            members = defaultdict(set)
            for row in obj['members']:
                i = scene.ids[row['frame']]
                if scene.frames[i]['robot'] != row['robot'] or row['part'] in tree(scene.frames[i])['aux']:
                    raise ValueError('Wrong source for shared ID')
                members[i].add(row['part'])
            native = {(scene.index[i],p) for i,parts in members.items() for p in parts}
            if native & handles:
                entities.append(dict(id=obj['id'],seed=(anchor,part) in native,
                                     revisits=sum(len(edge['revisits']) for edge in obj.get('links',[])),
                                     groups=_draw(scene,arm,members,tree,True),
                                     since=obj['since'],checks=obj['checks']))
        result['shared'] = dict(count=len(roster),entities=sorted(entities,key=lambda g:not g['seed']))
    return result

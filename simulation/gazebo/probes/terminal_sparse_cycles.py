"""Sparse E6 geometry checks for up to four rover origins.

No expected contact graph: every nonempty unordered bank is an observed
link, including a bank made entirely of aliases. Enumerate simple triangles
and squares, testing closure at *every* rover origin. A bridge does not gain
support merely because it can be attached to a consistent component.
"""
from collections import defaultdict
from itertools import combinations, permutations

import cv2
import numpy as np

from terminal_cycle import ANGLE, LIMIT


def _loops(banks):
    robots = sorted({r for link in banks for r in link})
    if len(robots)>4:
        raise ValueError('This probe covers at most four rovers')
    for size in (3,4):
        for root,*others in combinations(robots,size):
            for path in permutations(others):
                if path[0]>path[-1]:
                    continue  # one orientation per undirected cycle
                ring = (root,*path,root)
                steps = list(zip(ring,ring[1:]))
                links = tuple(tuple(sorted(step)) for step in steps)
                if all(link in banks for link in links):
                    yield links,steps


def _accepted(steps,banks,canonical):
    """Geometric join. A translation-only filter precedes all root tests.

    Split the loop A→B→C(→D)→A in C. For each half-loop combination
    evaluate the loop translation at A; never allocate a full transform
    per candidate product. Batches bound temporary matrix memory.
    """
    slots = [np.asarray(banks[tuple(sorted(pair))]) for pair in steps]
    walk,back = [],[]
    for (a,b),ids in zip(steps,slots):
        fwd = canonical[ids]
        inv = np.linalg.inv(fwd)
        if a>b:
            fwd,inv = inv,fwd
        walk.append(fwd)
        back.append(inv)
    left = (walk[1][None] @ walk[0][:,None]).reshape(-1,4,4)[:,:3,3]
    right = walk[2] if len(steps)==3 else (walk[3][None] @ walk[2][:,None]).reshape(-1,4,4)
    chunk = max(1,250_000//len(right))
    for start in range(0,len(left),chunk):
        xyz = left[start:start+chunk]
        delta = np.einsum('rij,lj->lri',right[:,:3,:3],xyz) + right[:,:3,3]
        i,j = np.nonzero(np.einsum('ijk,ijk->ij',delta,delta)<=(LIMIT+1e-8)**2)
        cols = list(divmod(i+start,len(walk[1])))
        cols.extend([j] if len(steps)==3 else divmod(j,len(walk[3])))
        for root in range(len(steps)):
            if not len(cols[0]):
                break
            # Compare the direct reverse step with the remaining path,
            # matching terminal_cycle.triangles at each of its three roots.
            order = [(root+k)%len(steps) for k in range(len(steps))]
            predicted = walk[order[1]][cols[order[1]]] @ walk[root][cols[root]]
            if len(steps)==4:
                predicted = walk[order[2]][cols[order[2]]] @ predicted
            last = order[-1]
            residual = np.linalg.inv(back[last])[cols[last]] @ predicted
            near = np.flatnonzero(np.linalg.norm(residual[:,:3,3],axis=1)<=LIMIT)
            # Same Rodrigues angle as pose_delta; the nominal 7° threshold
            # is not applied separately to yaw, pitch and roll.
            good = np.fromiter((np.linalg.norm(cv2.Rodrigues(residual[k,:3,:3])[0])<=ANGLE
                                for k in near),dtype=bool)
            cols = [c[near[good]] for c in cols]
        yield from zip(*(ids[col].tolist() for ids,col in zip(slots,cols)))


def _joint(relations,selected,cases,result):
    """Exact join on common certificate choices over all observed loops.

    Index each relation by prefix so the next transform must extend every
    loop containing that link. Python integers pack candidate sets and
    replay subsets, not numeric distances or weighted support.
    """
    if not relations or any(not rows for _,rows in relations):
        return
    if len(relations)==1:
        for row,available in relations[0][1]:
            if available & cases:
                for item in row:
                    result[item] |= available & cases
        return
    links = sorted({link for ring,_ in relations for link in ring})
    checks = [[] for _ in links]
    for ring,rows in relations:
        columns = sorted(range(len(ring)),key=lambda i:links.index(ring[i]))
        index = [defaultdict(int) for _ in ring]
        for row,available in rows:
            if not available & cases:
                continue
            prefix = ()
            for k,col in enumerate(columns):
                value = row[col]
                index[k][prefix] |= 1<<value
                prefix += (value,)
        prior = []
        for col,table in zip(columns,index):
            slot = links.index(ring[col])
            checks[slot].append((tuple(prior),table))
            prior.append(slot)

    path = [None]*len(links)
    def extend(slot,active):
        options = -1
        for columns,table in checks[slot]:
            options &= table.get(tuple(path[c] for c in columns),0)
            if not options:
                return 0
        found = 0
        while options:
            bit = options & -options
            options ^= bit
            node = bit.bit_length()-1
            mask = selected[node] & active
            if not mask:
                continue
            path[slot] = node
            if slot+1<len(links):
                mask = extend(slot+1,mask)
            result[node] |= mask
            found |= mask
        return found

    extend(0,cases)


def supports(edges,selections,visits=None):
    """Return original certificate indices for each named subset, without labels.

    When visits is supplied, visits[receipt] is a local visit cluster.
    The extra 'apart' arm requires a single closing loop with disjoint
    visits at each rover, not a simultaneous separated fleet assignment.
    Collapse duplicates only if both pose and visit support agree.
    """
    names = list(selections)
    chosen = [set(selections[name]) for name in names]
    masks = [0]*len(edges)
    for n,ids in enumerate(chosen):
        for i in ids:
            if not 0<=i<len(edges):
                raise ValueError('Missing certificate')
            masks[i] |= 1<<n
    banks = defaultdict(list)
    groups,ids,selected,transforms = {},{},[],[]
    visit_bits,occupied = {},[]
    for i,edge in enumerate(edges):
        if not masks[i]:
            continue
        if edge.source==edge.target:
            raise ValueError('Expected inter-rover transforms')
        pose = np.asarray(edge.canonical(),dtype=float)
        places = 0
        if visits is not None:
            if len(edge.frames)!=4 or not all(0<=f<len(visits) for f in edge.frames):
                raise ValueError('Expected visit labels for both pairs of receipts')
            # A visit label may be reused at another rover. Both fits count,
            # even if only the second supplied the certificate's transform.
            for robot,frame in zip((edge.source,edge.target)*2,edge.frames):
                places |= visit_bits.setdefault((robot,visits[frame]),1<<len(visit_bits))
        key = edge.link,pose.tobytes(),places
        if key not in groups:
            groups[key] = len(selected)
            banks[edge.link].append(len(selected))
            transforms.append(pose)
            occupied.append(places)
            selected.append(0)
        ids[i] = groups[key]
        selected[ids[i]] |= masks[i]
    canonical = np.asarray(transforms)
    present = defaultdict(int)
    for link,bank in banks.items():
        for item in bank:
            present[link] |= selected[item]
    triangle,cycle,joint = ([0]*len(selected) for _ in range(3))
    arms = dict(triangle=triangle,cycle=cycle,joint=joint)
    if visits is not None:
        arms['apart'] = [0]*len(selected)
    relations = []
    topology = [0]*len(names)
    for ring,steps in _loops(banks):
        active = (1<<len(names))-1
        for link in ring:
            active &= present[link]
        if not active:
            continue
        for n in range(len(names)):
            if active & (1<<n):
                topology[n] |= 1<<len(relations)
        rows = []
        for row in _accepted(steps,banks,canonical):
            mask = active
            for item in row:
                mask &= selected[item]
            if mask:
                rows.append((row,mask))
                for item in row:
                    cycle[item] |= mask
                    if len(ring)==3:
                        triangle[item] |= mask
                # Each rover belongs to exactly two adjacent loop links.
                if visits is not None and not any(occupied[item] & occupied[row[k-1]]
                                                  for k,item in enumerate(row)):
                    for item in row:
                        arms['apart'][item] |= mask
        relations.append((ring,rows))
    batches = defaultdict(int)
    for n,key in enumerate(topology):
        batches[key] |= 1<<n
    for key,cases in batches.items():
        _joint([r for k,r in enumerate(relations) if key & (1<<k)],selected,cases,joint)
    def expand(v,n):
        return {i for i in chosen[n] if v[ids[i]] & (1<<n)}
    return {name:{arm:expand(values,n) for arm,values in arms.items()}
            for n,name in enumerate(names)}


def support(edges,visits=None):
    return supports(edges,{None:range(len(edges))},visits)[None]

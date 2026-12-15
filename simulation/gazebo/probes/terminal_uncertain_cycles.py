"""E7 separated camera-loop controls on the unchanged E6 certificates.

Neither the intended overlap graph nor the noise scale is an input. An edge
has support iff it participates in at least one passing simple triangle or
square. This is existential evidence per certificate, not a joint solution.
"""
from collections import defaultdict

import cv2
import numpy as np

from terminal_cycle import ANGLE, LIMIT
from terminal_sparse_cycles import _loops
from terminal_uncertainty import CAP_M, cumulative_cost, residuals


LONG_M = 2.
ARMS = ('apart','camera','flat','uncertain','wide','long')


def _batches(slots,occupied,selected):
    """Join separated half-loops. Each mask bit denotes one replay subset."""
    def pairs(first,last):
        i,j = np.nonzero((occupied[first,None] & occupied[last])==0)
        a,b = first[i],last[j]
        valid = np.flatnonzero(selected[a] & selected[b])
        return a[valid],b[valid]

    a,b = pairs(*slots[:2])
    c,d = pairs(*slots[2:]) if len(slots)==4 else (slots[2],slots[2])
    if not len(c):
        return
    left = selected[a] & selected[b]
    right = selected[c] & selected[d]
    chunk = max(1,100_000//len(c))
    for offset in range(0,len(a),chunk):
        section = slice(offset,offset+chunk)
        # The two remaining corners, including the wraparound at A.
        i,j = np.nonzero(((occupied[b[section],None] & occupied[c])==0) &
                         ((occupied[a[section],None] & occupied[d])==0))
        i += offset
        valid = left[i] & right[j]
        keep = np.flatnonzero(valid)
        for start in range(0,len(keep),8192):
            batch = keep[start:start+8192]
            x,y = i[batch],j[batch]
            rows = [a[x],b[x],c[y]]
            if len(slots)==4:
                rows.append(d[y])
            yield rows,valid[batch]


def _angles_ok(residual):
    # Equivalent SO(3) trace test; at the boundary use E6's exact routine.
    rotation = residual[:,:3,:3]
    cosine = (np.trace(rotation,axis1=1,axis2=2)-1.)/2.
    limit = np.cos(ANGLE)
    ok = cosine>=limit
    for i in np.flatnonzero(np.abs(cosine-limit)<1.e-8):
        ok[i] = np.linalg.norm(cv2.Rodrigues(rotation[i])[0])<=ANGLE
    return ok


def _controls(rows,walk,reverse,back,photos,cameras,inverse,cost):
    """Check all rover origins and all 2N measured trigger camera origins.

    Conjugating a rover loop by either trigger pose changes its translation
    norm but not its angle. Only loops outside the 18 cm sphere need explicit
    covariance propagation: process noise is positive semidefinite.
    """
    count,size = len(rows[0]),len(rows)
    e6 = np.ones(count,dtype=bool)
    distance = np.empty((count,2*size))
    active = np.arange(count)
    for k in range(size):
        a,b = k,(k+1)%size
        pred = walk[rows[b][active]] @ walk[rows[a][active]]
        if size==4:
            c = (k+2)%size
            pred = walk[rows[c][active]] @ pred
        residual = back[rows[k-1][active]] @ pred
        good = _angles_ok(residual)
        e6[active] &= np.linalg.norm(residual[:,:3,3],axis=1)<=LIMIT
        # A local rover frame occurs twice: once on arrival and once on
        # departure. A fit at the far end of a lever arm can fail here.
        for col,idx in ((2*k-1,photos[rows[k-1][active],1]),
                        (2*k,photos[rows[k][active],0])):
            pos = cameras[idx,:3,3]
            delta = np.einsum('bij,bj->bi',residual[:,:3,:3],pos)+residual[:,:3,3]-pos
            distance[active,col] = np.linalg.norm(delta,axis=1)
        good &= e6[active] | (np.maximum(distance[active,2*k-1],distance[active,2*k])<=LONG_M)
        active = active[good]
        if not len(active):
            return {}

    residual_m = distance[active].max(axis=1)
    strict = active[residual_m<=LIMIT]
    result = dict(apart=active[e6[active]],camera=strict,flat=active[residual_m<=CAP_M])
    result['wide'] = active[residual_m<=LONG_M]
    pending = active[(residual_m>LIMIT) & (residual_m<=LONG_M)]
    if len(pending):
        # Steps are T_currentCamera_nextCamera, multiplied left to right.
        # Alternate a measured cross-rover fit with the local path from
        # that arrival camera to this rover's next partner encounter.
        chain = np.empty((len(pending),2*size,4,4))
        costs = np.zeros((len(pending),2*size,2))
        for k,row in enumerate(rows):
            ids = row[pending]
            a,b = photos[ids].T
            c = photos[rows[(k+1)%size][pending],0]
            chain[:,2*k] = inverse[a] @ reverse[ids] @ cameras[b]
            chain[:,2*k+1] = inverse[b] @ cameras[c]
            costs[:,2*k+1,0] = cost[b]
            costs[:,2*k+1,1] = cost[c]
        remaining = np.arange(len(pending))
        for root in range(2*size):
            test = remaining[distance[pending[remaining],root]>LIMIT]
            if not len(test):
                continue
            order = (np.arange(2*size)+root)%(2*size)
            _,_,squared = residuals(chain[test[:,None],order],costs[test[:,None],order])
            bad = test[~(squared<=1.)]
            if len(bad):
                remaining = np.setdiff1d(remaining,bad,assume_unique=True)
        pending = pending[remaining]
    result['long'] = np.concatenate((strict,pending))
    result['uncertain'] = np.concatenate((strict,pending[distance[pending].max(axis=1)<=CAP_M]))
    return result


def supports(edges,selections,visits,frames):
    """Return original certificate indices per named replay subset.

    Pass all measured frames in receipt order, including those withheld
    from retrieval. visits is E6's checked 4 m proximity partition. Both
    RGB-D fits determine separation; the second supplies pose and cameras.
    """
    names = list(selections)
    chosen = [set(selections[name]) for name in names]
    masks = [0]*len(edges)
    for n,ids in enumerate(chosen):
        for i in ids:
            if not 0<=i<len(edges):
                raise ValueError('Missing certificate')
            masks[i] |= 1<<n
    if len(visits)!=len(frames):
        raise ValueError('Expected one visit label per receipt')
    banks = defaultdict(list)
    groups,ids,visit_bits = {},{},{}
    transforms,triggers,occupied,selected = [],[],[],[]
    for i,e in enumerate(edges):
        if not masks[i]:
            continue
        if e.source==e.target or len(e.frames)!=4 or not all(0<=f<len(frames) for f in e.frames):
            raise ValueError('Expected two inter-rover pairs of receipts')
        places = 0
        for robot,frame in zip((e.source,e.target)*2,e.frames):
            places |= visit_bits.setdefault((robot,visits[frame]),1<<len(visit_bits))
        pair = tuple(e.frames[2:])
        if e.source>e.target:
            pair = pair[::-1]
        pose = np.asarray(e.canonical(),dtype=float)
        key = e.link,pose.tobytes(),places,pair
        if key not in groups:
            groups[key] = len(selected)
            banks[e.link].append(len(selected))
            transforms.append(pose)
            triggers.append(pair)
            occupied.append(places)
            selected.append(0)
        ids[i] = groups[key]
        selected[ids[i]] |= masks[i]

    out = {arm:[0]*len(selected) for arm in ARMS}
    if selected:
        cameras = np.stack([f['T_local_camera'] for f in frames]).astype(float)
        inverse = np.linalg.inv(cameras)
        cost = cumulative_cost(frames)
        selected = np.asarray(selected,dtype=object)
        occupied = np.asarray(occupied,dtype=object if len(visit_bits)>63 else np.int64)
        canonical = np.stack(transforms)
        inv_canonical = np.linalg.inv(canonical)
        for links,steps in _loops(banks):
            walk,reverse = canonical.copy(),inv_canonical.copy()
            photos = np.asarray(triggers)
            slots = [np.asarray(banks[link]) for link in links]
            for (a,b),bank in zip(steps,slots):
                if a>b:
                    walk[bank],reverse[bank] = inv_canonical[bank],canonical[bank]
                    photos[bank] = photos[bank,::-1]
            # Match E6's exact inverse-of-reverse at every origin.
            back = np.linalg.inv(reverse)
            for rows,mask in _batches(slots,occupied,selected):
                arms = _controls(rows,walk,reverse,back,photos,cameras,inverse,cost)
                for arm,keep in arms.items():
                    if len(keep):
                        bits = mask[keep].tolist()
                        for row in rows:
                            for item,available in zip(row[keep].tolist(),bits):
                                out[arm][item] |= available
    return {name:{arm:{i for i in chosen[n] if values[ids[i]] & (1<<n)}
                  for arm,values in out.items()} for n,name in enumerate(names)}

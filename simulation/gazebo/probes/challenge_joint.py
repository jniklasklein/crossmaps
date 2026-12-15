"""E11 exploratory one-place loop. Joint witness, not three separate votes."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations, product

import numpy as np

from s3e_replay import e8
from terminal_cycle import LIMIT, ANGLE


def closes(poses, origins, report=None):
    """T_BA, T_CB, T_CA. Test a rigid residual at every involved camera."""
    ab, bc, ac = poses
    error = np.linalg.inv(ac) @ bc @ ab
    cosine = (np.trace(error[:3,:3])-1)/2.
    if not np.isfinite(cosine) or cosine < np.cos(ANGLE):
        return False
    worst = 0.
    # Express B and C camera origins in A before applying the same residual.
    for T, group in zip((np.eye(4),ab,ac), origins):
        p = (group - T[:3,3]) @ T[:3,:3]
        delta = p @ (error[:3,:3] - np.eye(3)).T + error[:3,3]
        distances = np.linalg.norm(delta,axis=1)
        if not (distances<=LIMIT).all():
            return False
        worst = max(worst,float(distances.max()))
    if report is not None:
        report.append((worst,float(np.degrees(np.arccos(np.clip(cosine,-1.,1.))))))
    return True


def joint(frames, poses, edges, order, coherent, singles, positive, material, *, seed=None):
    """One native certificate per side, no shared exposure between sides.

    Allow one side to reuse an exposure internally. All three sides must
    supply two measured fits. Require layout support on both independent
    sides. Search only disjoint witnesses and minimize worst closure.
    """
    sides = defaultdict(list)
    agents = {}
    local = [f['T_local_camera'] for f in frames]
    transforms = {}
    for k in sorted(coherent, key=lambda i:tuple(order[p] for p in e8.covers(edges,i)[::-1])):
        edge = edges[k]
        if not all(frames[i]['robot_id'] in singles for i in edge.frames):
            continue
        a,b = e8.covers(edges,k)
        for p in (a,b):
            i,j = p
            agents[i],agents[j] = edge.source,edge.target
            if p not in transforms:
                T = local[j] @ poses[p] @ np.linalg.inv(local[i])
                transforms[p] = T if edge.source<edge.target else np.linalg.inv(T)
        sides[edge.link].append((a,b))

    @lru_cache(None)
    def inspect(pair):
        return (not material(pair), positive(pair))

    picks = {}
    first = {}
    stats = defaultdict(int)
    # This pilot makes a joint, atomic decision only for a three-agent
    # component. Do not mix witnesses with inconsistent shared edges.
    if len(set(agents.values()))!=3:
        return first,picks,{}
    if seed is not None:
        # Sensitivity control only: permute before filtering so the same
        # pair of arms has identical relative order on shared candidates.
        rng = np.random.default_rng(seed)
        for key in sorted(sides):
            rng.shuffle(sides[key])
    for a,b,c in combinations(sorted(set(agents.values())),3):
        links = (a,b),(b,c),(a,c)
        if not all(link in sides for link in links):
            continue
        def ready(link):
            for ps in sides[link]:
                ids = frozenset(i for p in ps for i in p)
                if len(ids)<3 or not all(inspect(p)[0] for p in ps):
                    continue
                yield ps,ids,len(ids)==4 and any(inspect(p)[1] for p in ps)
        banks = [list(ready(link)) for link in links]
        stats['three_sides'] += 1
        if sum(any(s for _,_,s in bank) for bank in banks)<2:
            continue
        def witnesses():
            for x,y in product(*banks[:2]):
                if not (x[2] or y[2]) or not x[1].isdisjoint(y[1]):
                    continue
                used = x[1] | y[1]
                for z in banks[2]:
                    if (z[2] or x[2] and y[2]) and used.isdisjoint(z[1]):
                        yield (x,y,z),used | z[1]
        best = np.inf
        for checked,(parts,used) in enumerate(witnesses()):
            if checked>=1024:
                stats['capped'] = 1
                break
            stats['disjoint'] += 1
            origins = [np.stack([local[i][:3,3] for i in used if agents[i]==r])
                       for r in (a,b,c)]
            if not closes([transforms[ps[1]] for ps,_,_ in parts], origins):
                continue
            stats['closed'] += 1
            for link,(ps,_,_) in zip(links,parts):
                first.setdefault(link,ps)
            proof = []
            if not all(closes([transforms[p] for p in sample], origins, proof)
                       for sample in product(*(ps for ps,_,_ in parts))):
                continue
            stats['robust'] += 1
            risk = max(max(m/LIMIT,np.radians(deg)/ANGLE) for m,deg in proof)
            if risk>=best:
                continue
            best = risk
            stats['witness'] = dict(distinct=len(used), checks=len(proof),
                                    worst_m=max(d for d,_ in proof),
                                    worst_deg=max(r for _,r in proof))
            for link,(ps,_,_) in zip(links,parts):
                picks[link] = ps
    return first,picks,dict(stats)

"""E12: two-party archived evidence planning. No truth, site IDs or third observer."""
from collections import defaultdict
from functools import lru_cache
from itertools import combinations
import math

import numpy as np

from benchmark_alignment_aliases import Trial
from collab_material_evidence import contradiction
from duo_coverage import Coverage
from s3e_replay import ev, e8
from terminal_active import material_score, similarity, cold_start, MIN_BASELINE
from terminal_cycle import LIMIT, ANGLE


def plan(frames, order, visits, sizes=None):
    """Choose one target per receiving peer and remote place, then expand.

    Operates on summaries only: local orientation and FP16 appearance. A packet
    enables every already-ranked query for its target. No new query is inserted.
    """
    robots = [f['robot_id'] for f in frames]
    cold = cold_start(order,robots,visits)
    plans = dict(full=order,first=cold)
    if len(set(visits))!=2:
        return plans
    dino = similarity([f['global_descriptor'] for f in frames])
    material = material_score(frames,dino)
    axes = np.stack([f['T_local_camera'][:3,2] for f in frames])
    separation = np.arccos(np.clip(axes@axes.T,-1,1))
    # A keyframe is useful if it has a plausible match. Prefer coverage
    # not already represented by another packet. Compare only local axes.
    targets = defaultdict(dict)
    for q,t in order:
        targets[robots[q]].setdefault(t,[]).append(q)
    # A requester can plan a complementary pair with its peer before
    # transferring either packet. No access to remote depth or fit success.
    centers = np.stack([f['T_local_camera'][:3,3] for f in frames])
    motion = np.linalg.norm(centers[:,None]-centers[None,:],axis=2)
    proposals = []
    for (a,b),(c,d) in combinations(order,2):
        if len({a,b,c,d})<4:
            continue
        x,y = (c,d) if robots[a]==robots[c] else (d,c)
        if max(motion[a,x],motion[b,y])<MIN_BASELINE:
            continue
        # Mean change of sightline plus translation relative to a 4 m
        # visit. Limit the benefit of turning to a quarter turn.
        spread = min(1.,(separation[a,x]+separation[b,y])/math.pi)
        shift = min(1.,(motion[a,x]+motion[b,y])/4.)
        score = min(material[a,b],material[c,d])
        proposals.append((score*(1+spread+shift),score,b,d))
    for strategy in ('joint','pooled'):
        selected = set()
        for budget in (1,2,3,4):
            room = sum(min(budget,len(by_target)) for by_target in targets.values())
            for _,_,b,d in sorted(proposals,reverse=True):
                proposed = selected|{b,d}
                if len(proposed)>room:
                    continue
                if strategy=='joint' and any(sum(i in group for i in proposed)>budget
                                             for group in targets.values()):
                    continue
                selected = proposed
                if len(selected)==room:
                    break
            plans[strategy+str(budget)] = {p:n for p,n in order.items() if p[1] in selected}
    def diverse(by_target, selected, remaining):
        def rank(t):
            peers = [x for x in selected if robots[x]==robots[t]]
            best = max(material[q,t] for q in by_target[t])
            novelty = min((separation[t,x] for x in peers),default=0.)
            return best*(1+min(1.,novelty/(math.pi/2))),len(by_target[t]),-t
        return max(remaining,key=rank)

    chosen = set()
    for budget in (1,2,3,4):
        for by_target in targets.values():
            remaining = set(by_target)-chosen
            if remaining:
                chosen.add(diverse(by_target,chosen,remaining))
        plans['pick'+str(budget)] = {p:n for p,n in order.items() if p[1] in chosen}
        plans['early'+str(budget)] = {p:n for p,n in order.items()
                                     if p[1] in list(targets[robots[p[0]]])[:budget]}
    if sizes is not None:
        # Match the total cost of the earliest packets separately per link.
        # A sender advertises encoded lengths, never fit results. Re-plan
        # each cap independently; these need not be nested caches.
        ranking = sorted(proposals,reverse=True)
        for budget in (1,2,3,4):
            early = {t for q,t in plans['early'+str(budget)]}
            cap = sum(sizes[t] for t in early)
            for strategy in ('bounded','balanced'):
                selected = set()
                if strategy=='bounded':
                    for _,_,b,d in ranking:
                        added = selected|{b,d}
                        if len(added)<=len(early) and sum(sizes[t] for t in added)<=cap:
                            selected = added
                else:
                    for _ in range(budget):
                        for by_target in targets.values():
                            remaining = {t for t in by_target if t not in selected
                                         and sizes[t]+sum(sizes[x] for x in selected)<=cap}
                            if remaining:
                                selected.add(diverse(by_target,selected,remaining))
                plans[strategy+str(budget)] = {p:n for p,n in order.items() if p[1] in selected}
    return plans


class Decisions:
    """Compare same and opposite query directions in one pair of local frames."""

    def __init__(self,frames,poses):
        self.frames = frames
        self.poses = poses
        self.origins = np.stack([f['T_local_camera'] for f in frames])
        self.inverse = np.linalg.inv(self.origins)
        self.coverage = Coverage(frames,poses)
        self.history = ev.MajorityHistory(frames)
        self.trial = Trial(ev.CONFIG,'global',{})
        for f in frames:
            self.trial._cache_features(f)
        self.motion = lru_cache(None)(self._motion)
        self.test = lru_cache(None)(self._test)

    def _motion(self,first,second):
        i,j = first
        k,l = second
        if self.frames[i]['robot_id']!=self.frames[k]['robot_id']:
            k,l = l,k
        if not all(self.trial._distinct_views(self.frames[a],self.frames[b])
                   for a,b in ((i,k),(j,l))):
            return False
        def T(p):
            x,y = p
            h = self.origins[y] @ self.poses[p] @ self.inverse[x]
            return h if self.frames[i]['robot_id']==self.frames[x]['robot_id'] else np.linalg.inv(h)
        h,g = T(first),T(second)
        r = np.linalg.inv(g) @ h
        if (np.trace(r[:3,:3])-1)/2 < np.cos(ANGLE):
            return False
        for P,Q in ((h,g),(np.linalg.inv(h),np.linalg.inv(g))):
            d,_ = ev.geometry.pose_delta(P,Q)
            if d>LIMIT:
                return False
        for x,y in ((i,j),(k,l)):
            for a,b in ((x,y),(y,x)):
                P,Q = (h,g) if a==x else (np.linalg.inv(h),np.linalg.inv(g))
                pos = self.origins[a][:3,3]
                if np.linalg.norm((P-Q)[:3]@np.r_[pos,1.])>LIMIT:
                    return False
        return True

    def _test(self,p):
        a,b = [self.frames[i] for i in p]
        # Material test expects (target, source, T_target_source).
        return (not contradiction(b,a,self.poses[p]),
                self.history._edge(a['id'],b['id'],self.poses[p]))

    def decide(self,schedule,records,edges,visits,flags):
        blocked,coherent = e8.compile_round(records,edges,schedule,visits)
        names = ('agreement','guards','layout','novel','turn','both','parallax','duo')
        selected = dict.fromkeys(names)
        best = dict.fromkeys(names,2.)
        fits = [p for p in schedule if p in self.poses]
        # Single-place fallback only. Never count the absence of rivals
        # as passing a failed E8 challenge in a multi-place archive.
        if len(set(visits))==2:
            for a,b in combinations(fits,2):
                if len({*a,*b})<4 or not self.motion(a,b):
                    continue
                value = self.coverage.fraction(a,b)
                if value is None:
                    continue
                safe = (not blocked and not flags[a] and not flags[b]
                        and self.test(a)[0] and self.test(b)[0])
                positive = safe and (self.test(a)[1] or self.test(b)[1])
                other = b if self.frames[a[0]]['robot_id']==self.frames[b[0]]['robot_id'] else b[::-1]
                shifts = [float(np.linalg.norm(self.origins[x,:3,3]-self.origins[y,:3,3]))
                          for x,y in zip(a,other)]
                translated = max(shifts)>=MIN_BASELINE
                tests = (True,safe,positive,safe and value<=.5,positive and value<=.5,
                         positive and min(shifts)>=MIN_BASELINE and value<=.5,
                         positive and translated,positive and translated and value<=.5)
                for name,keep in zip(names,tests):
                    if keep and value<best[name]:
                        best[name] = value
                        selected[name] = dict(pairs=(a,b),repeat=value,shifts=shifts)
        return dict(checks=len(schedule),verified=len(fits),blocked=len(blocked),
                    coherent=len(coherent),selected=selected)

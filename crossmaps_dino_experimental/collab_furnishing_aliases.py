"""Reversible, session-local names for independently tracked, reobserved surfaces.

This is an entity-graph read model. It neither reassigns a captured pixel nor
promotes a cross-rover link. Spatial adjacency, DINO alone, or a single
overlapping capture is never a positive. Conflicting local labels remain
separate (e.g. two neighboring similar pots).
"""
from collections import defaultdict
from itertools import combinations, product

import cv2
import numpy as np

from collab_compact_links import _candidate, _match
from collab_object_certificates import _observation


def _witnesses(left, right):
    """Two different capture/view pairs must support the *same measured patch*."""
    matches = []
    for a, b in product(left, right):
        hit = _match(a, b) if _candidate(a, b) else None
        # Co-visible disjoint owners are negative evidence, not a track handoff.
        if a['fid'] == b['fid'] and (not hit or min(hit['coverages']) < .65):
            return
        if hit and min(hit['coverages']) >= .58 and max(hit['coverages']) >= .75 and hit['dino'] >= .82:
            matches.append((a, b, hit))
    for (a,b,m), (c,d,n) in combinations(sorted(matches, key=lambda v:-v[2]['score']), 2):
        # Do not count the reverse of the same capture pair as a second view.
        if {a['fid'], b['fid']} == {c['fid'], d['fid']}: continue
        def distinct(x,y):
            p,q=x['pose'],y['pose']
            return x['fid']!=y['fid'] and float(np.mean(np.abs(x['thumb']-y['thumb'])))>=.12 and (
                    np.linalg.norm(p[:3,3]-q[:3,3]) >= .10 or
                    p[:3,2]@q[:3,2] <= .981)  # ~11 degrees
        if distinct(a,c) and distinct(b,d):
            return [m,n]


def _incumbent(a, b, seen, stamp):
    """When two detectors are born together, keep the track that stayed visible.

    Use only the prefix before either could have proved the two-view alias.
    Choosing today's longest track would rename an established node again.
    """
    first = {x: sorted((stamp[f], f) for f in seen[x]) for x in (a, b)}
    if first[a][0] == first[b][0]:
        cutoff = max(first[a][1], first[b][1])  # both tracks need >=2 distinct captures
        for _, fid in sorted((stamp[f], f) for f in seen[a] ^ seen[b]):
            if (stamp[fid], fid) >= cutoff:
                break
            return a if fid in seen[a] else b
    return min((a, b), key=lambda x: (first[x][0], x))


def _witness_bank(rows):
    """Keep the complete original 12-view prefix; *append* early novel directions.

    The thirteenth observation cannot evict an existing positive witness. For
    a long parked prefix keep room to discover the first independent viewpoint.
    This bounds expensive cross-frame proposals, not same-capture vetoes.
    """
    chosen = list(rows[:12])
    for o in rows[12:]:
        if len(chosen) >= 16:
            break
        if all(np.linalg.norm(o['pose'][:3,3]-c['pose'][:3,3]) >= .10 or
               o['pose'][:3,2] @ c['pose'][:3,2] <= .981 for c in chosen):
            chosen.append(o)
    return chosen


def _coherent(rows):
    """All input captures must support a compact stationary source hypothesis."""
    if np.ptp(np.stack([o['center'] for o in rows]),axis=0).max() > .09+.4*np.median([o['extent'] for o in rows]):
        return False
    if any(o['dino'] is None and o['mem'] is None for o in rows):
        return False
    # Growth/appearance switches cannot be hidden by picking just two good views.
    # Reject gross appearance disagreement. Use capture descriptors if available;
    # pooled track descriptors are only a fallback, never compared across spaces.
    for field in ('dino', 'mem'):
        vectors=[o[field] for o in rows if o[field] is not None and
                 (field=='dino' or o['dino'] is None)]
        if len(vectors)>1:
            anchor=vectors[0]
            if any(v.shape!=anchor.shape or not np.isfinite(v).all() or
                   np.dot(anchor,v) < .60 * max(1e-9,np.linalg.norm(anchor)*np.linalg.norm(v)) for v in vectors):
                return False
    return True


def _components(candidates):
    """Bound narrow work by complete rival component, never evaluate half a race."""
    parent={}
    def root(u):
        parent.setdefault(u,u)
        while parent[u]!=u:
            parent[u]=parent[parent[u]];u=parent[u]
        return u
    for a,b in candidates:
        ra,rb=root(a),root(b)
        if ra!=rb:parent[max(ra,rb)]=min(ra,rb)
    components=defaultdict(list)
    for a,b in candidates:components[root(a)].append((a,b))
    return components.values()


def _frame_measurements(f):
    grouped=defaultdict(list); seen=set(); observations={}
    for s in f.get('surfaces',()):
        local=s.get('entity_id')
        if local is None or str(local).startswith(('wall:','floor:')):continue
        local=str(local);seen.add(local)
        if s.get('quality',0)>=.3: grouped[local].append(s)
    if not grouped or any(f.get(k) is None for k in ('rgb','depth','K','T_local_camera')):
        return seen,observations
    thumb=f.get('_view_thumbnail')
    if thumb is None:
        gray=cv2.resize(cv2.cvtColor(f['rgb'], cv2.COLOR_BGR2GRAY),(64,48)).astype(np.float32)
        thumb=(gray-gray.mean())/max(10.,float(gray.std()))
    for local,ss in grouped.items():
        o=_observation(f,local,ss,np.asarray(f['T_local_camera']),min_extent=.045)
        if o and o['extent']<=.8:
            o['tone']=np.median(o['cols'],axis=0);o['thumb']=thumb;observations[local]=o
    return seen,observations


class FurnishingAliasCache:
    """Instance-scoped disposable work cache for immutable retained sensor packets.

    Each call discards evicted captures. Session, object identity, source pose,
    and replaceable payload references participate in the key. No live estimator
    decision is restored from disk, and sources that share an ID cannot collide.
    """
    def __init__(self):
        self.frames={};self.pairs={};self.coviews={};self.generation=0;self.diagnostics={}

    def prune(self,keys):
        gone=set(self.frames)-keys
        if gone:
            for key in gone: del self.frames[key]
            self.pairs.clear();self.coviews.clear()

    def observe(self,f):
        key=(f['robot_id'],f['session_id'],f['id'])
        signature=(id(f),f['stamp_ns'],f.get('feature_space_id'),
            np.asarray(f.get('T_local_camera',[]),dtype=float).tobytes(),
            *(id(f.get(k)) for k in ('rgb','depth','K','surfaces','_view_thumbnail')),
            tuple((s.get('local_id'),s.get('entity_id'),s.get('quality'),id(s.get('points_camera')),
                   id(s.get('dino')),id(s.get('capture_dino')),id(s.get('clip'))) for s in f.get('surfaces',())))
        old=self.frames.get(key)
        if old is not None and old[0] is f and old[1]==signature:return old[2:]
        seen,observations=_frame_measurements(f)
        self.generation+=1
        row=(f,signature,seen,observations,self.generation)
        if len(self.frames)<512 or old is not None:self.frames[key]=row
        return row[2:]


def furnishing_aliases(frames,cache=None):
    """Return isolated, direct two-owner groups. Never chain adjacent tracks.

    Combines only capture-local measurements and the source odometry (nothing
    needs the other rover's ground truth or estimated registration). A crowded
    candidate budget abstains on whole rival components rather than choosing
    winners without testing their alternatives. Bounded by the evidence bank;
    no mutable identity history survives a replay or reset.
    """
    sessions=defaultdict(list)
    for f in frames:
        sessions[(f['robot_id'],f['session_id'])].append(f)
    cache=cache if cache is not None else FurnishingAliasCache()
    cache.diagnostics={}
    cache.prune({(r,s,f['id']) for (r,s),bank in sessions.items() if len(bank)<=512 for f in bank})
    aliases=[]
    for (robot,session), bank in sorted(sessions.items()):
        if len(bank)>512:continue  # exceeds even the production native retention ceiling
        tracks=defaultdict(list); seen=defaultdict(set); stamp={}; spaces={}; bad=set(); generations={}
        for f in sorted(bank,key=lambda f:(f['stamp_ns'],f['id'])):
            stamp[f['id']]=f['stamp_ns']
            owners,observations,generations[f['id']]=cache.observe(f)
            for local in owners:
                seen[local].add(f['id'])
                space=f.get('feature_space_id')
                if spaces.setdefault(local,space)!=space: bad.add(local)
                if local in observations:tracks[local].append(observations[local])
        # All retained direct captures of an accepted source ID must be
        # explainable as a compact support; never borrow one good witness from
        # an otherwise mixed track occupying several objects.
        tracks={k:v for k,v in tracks.items() if k not in bad and spaces[k] and 2<=len(v)
                and len(v)==len(seen[k]) and _coherent(v)}
        all_rows={u:{o['fid']:o for o in rows} for u,rows in tracks.items()}
        selected={u:_witness_bank(rows) for u,rows in tracks.items()}
        selected_fids={u:{o['fid'] for o in rows} for u,rows in selected.items()}
        centers={k:np.median([o['center'] for o in v],axis=0) for k,v in tracks.items()}
        cells=defaultdict(list)
        for k,p in centers.items(): cells[tuple(np.floor(p/.25).astype(int))].append(k)
        candidates=[];uncertain=set()
        for k,p in centers.items():
            cell=np.floor(p/.25).astype(int)
            for delta in product((-1,0,1),repeat=3):
                others=cells.get(tuple(cell+delta),())
                if len(others)>96 or (others and len(cells[tuple(cell)])>96):
                    # No tested winner can depend on a skipped crowded neighborhood.
                    # Every endpoint of a skipped candidate sees the same condition
                    # when it visits the opposite cell.
                    uncertain.add(k)
                    continue
                for j in others:
                    if k>=j or spaces[k]!=spaces[j] or not (k.startswith('mask:') or j.startswith('mask:')):continue
                    if np.linalg.norm(p-centers[j])<=.20:
                        if len(candidates)>=16384:
                            uncertain.update((k,j))
                        else:
                            candidates.append((k,j))
        def extras(a,b):
            return (seen[a]&seen[b])-(selected_fids[a]&selected_fids[b])
        def cost(component):
            return sum(len(selected[a])*len(selected[b])+len(extras(a,b)) for a,b in component)
        budget=8192;admitted=[];skipped=0
        for component in sorted(_components(candidates),key=lambda pairs:(
                min(stamp[tracks[u][0]['fid']] for pair in pairs for u in pair),min(pairs))):
            needed=cost(component)
            if needed>budget or any(u in uncertain for pair in component for u in pair):
                skipped+=len(component);continue
            budget-=needed;admitted.extend(component)
        cache.diagnostics[robot,session]=dict(eligible_tracks=len(tracks),admitted_pairs=len(admitted),
              skipped_candidate_pairs=skipped,crowded_owners=len(uncertain))
        hits={};counts=defaultdict(int)
        for a,b in admitted:
            key=(robot,session,a,b,tuple(generations[o['fid']] for o in selected[a]),
                    tuple(generations[o['fid']] for o in selected[b]))
            if key not in cache.pairs:
                if len(cache.pairs)>=8192:cache.pairs.clear()
                cache.pairs[key]=_witnesses(selected[a],selected[b])
            witnesses=cache.pairs[key]
            if witnesses:
                # Independently test *all* joint views outside the proposal bank.
                # A single split contact can retract an otherwise proven ID.
                def compatible(fid):
                    ck=(robot,session,a,b,generations[fid])
                    if ck not in cache.coviews:
                        x,y=all_rows[a][fid],all_rows[b][fid]
                        m=_match(x,y) if _candidate(x,y) else None
                        if len(cache.coviews)>=16384:cache.coviews.clear()
                        cache.coviews[ck]=bool(m and min(m['coverages'])>=.65)
                    return cache.coviews[ck]
                if not all(compatible(fid) for fid in sorted(extras(a,b))):continue
                hits[a,b]=witnesses;counts[a]+=1;counts[b]+=1
        for (a,b),w in sorted(hits.items()):
            if max(counts[a],counts[b])!=1:continue
            aliases.append(dict(robot_id=robot,session_id=session,local_ids=sorted((a,b)),
                    canonical_local_id=_incumbent(a,b,seen,stamp), witnesses=sorted({f for h in w for f in h['frames']}),
                    method='reciprocal_measured_surface_revisit'))
    return aliases

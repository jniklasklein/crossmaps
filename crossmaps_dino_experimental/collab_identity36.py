"""E36: reversible object identities downstream of an aligned camera graph.

Evidence is keyed by source session, native track AND capture. Group labels
never cross a frame boundary. No reranking, reference labels or text queries.
Replay supplies final poses and both local memories, not wire-only features.
"""
from collections import defaultdict
from dataclasses import dataclass
from hashlib import sha256
from itertools import combinations
import json

import cv2
import numpy as np


def _unit(vector):
    if vector is None:
        return None
    scale = np.linalg.norm(vector)
    return vector / scale if np.isfinite(scale) and scale > 1e-6 else None


@dataclass(eq=False)
class Observation:
    key: tuple
    frame: str
    owner: str | None
    camera: np.ndarray
    xyz: np.ndarray
    low: np.ndarray
    high: np.ndarray
    dino: np.ndarray
    clip: np.ndarray | None


def _observe(frame):
    pose = frame['pose']
    result = {}
    for part, raw in sorted(frame['parts'].items()):
        # An auxiliary mask can overlap several objects. It never gives
        # them a shared handle, including in the one-shot comparison.
        if raw['aux'] or raw['recognition_only'] or not .30 <= raw['quality'] <= 1:
            continue
        dino = _unit(raw['dino'])
        p = raw['points']
        p = p[np.isfinite(p).all(axis=1) & (p[:, 2] > .12) & (p[:, 2] <= 12.)]
        if dino is None or len(p) < 6:
            continue
        pts = np.ascontiguousarray(p @ pose[:3, :3].T + pose[:3, 3], np.float32)
        key = (frame['robot'], frame['session'], part)
        result[part] = Observation(key, frame['id'], raw['owner'], frame['local'], pts,
                                   pts.min(0), pts.max(0), dino, _unit(raw['clip']))
    return result


def _motion(a, b):
    """Pose baseline on the same agent. Not an image-change test."""
    x,y = a.camera,b.camera
    return a.frame != b.frame and (
        np.linalg.norm(x[:3,3] - y[:3,3]) >= .12 or
        np.sum(x[:3,:3]*y[:3,:3]) <= 1 + 2*np.cos(np.deg2rad(6)))


def _contact(a, b, radius):
    """Minimum directional overlap. Reject repeated support on tiny patches."""
    if np.any(a.low > b.high+radius) or np.any(b.low > a.high+radius):
        return 0.
    fractions = []
    for p,q in ((a.xyz,b.xyz),(b.xyz,a.xyz)):
        d,_ = cv2.batchDistance(p,q,cv2.CV_32F,K=1)
        n = int(np.count_nonzero(d < radius))
        if n < 6:
            return 0.
        fractions.append(n/len(p))
    return min(fractions)


def _agreement(a, b):
    dino = float(a.dino @ b.dino)
    if dino < .70:
        return 0.
    clip = None if a.clip is None or b.clip is None else float(a.clip @ b.clip)
    if clip is not None and clip < .50:
        return 0.
    fraction = _contact(a,b,.06)
    if fraction < .25:
        return 0.
    # A viewpoint change can weaken DINO. Require better geometry and a
    # second visual descriptor to compensate, never text-query similarity.
    if dino < .80 and (fraction < .40 or clip is None or clip < .80):
        return 0.
    return .65*fraction + .35*dino


def _continuous(a, b):
    # A native handle alone must not move identity to a new surface.
    return a is b or (a.dino @ b.dino >= .70 and _contact(a,b,.12) >= .25)


@dataclass(frozen=True)
class Witness:
    left: Observation
    right: Observation
    check: int
    available: int
    score: float
    ranked: bool
    revisit: bool = False

    @property
    def key(self):
        return self.left.key, self.right.key


def _matches(event, query, target):
    """Direct hypotheses, plus reciprocal tests of all visible competitors."""
    ranked = {(p['a'],p['b']) for p in event['pairs']}
    scores, by_left, by_right = {}, defaultdict(list), defaultdict(list)
    for i,a in query.items():
        for j,b in target.items():
            value = _agreement(a,b)
            if value:
                scores[i,j] = value
                by_left[i].append(value)
                by_right[j].append(value)

    def winner(values, score):
        return score == max(values) and (len(values)==1 or score-sorted(values)[-2] >= .06)

    direct, verified = [], []
    for i,j in sorted(set(scores) | ranked):
        if i not in query or j not in target:
            continue
        x,y = sorted((query[i],target[j]),key=lambda p:p.key)
        score = scores.get((i,j),0.)
        w = Witness(x,y,event['check'],event['available'],score,(i,j) in ranked)
        if w.ranked:
            direct.append(w)
        if score and winner(by_left[i],score) and winner(by_right[j],score):
            verified.append(w)
    return direct,verified


def _corroborate(rows, seeded):
    """Two genuinely different views per agent, not two check numbers."""
    ordered = sorted(rows,key=lambda w:(w.available,w.check))
    for j,b in enumerate(ordered):
        for a in ordered[:j]:
            if seeded and not (a.ranked or b.ranked):
                continue
            if (not _motion(a.left,b.left) or not _motion(a.right,b.right)
                    or not _continuous(a.left,b.left) or not _continuous(a.right,b.right)):
                continue
            # Later evidence must agree directly with a witness, not a
            # single-linkage chain that can walk along a row of chairs.
            support = [w for w in ordered if any(
                _continuous(w.left,v.left) and _continuous(w.right,v.right) for v in (a,b))]
            return b.available, support
    return None


def _identifier(key):
    return 'S'+sha256(json.dumps(key,separators=(',',':')).encode()).hexdigest()[:12]


def _components(links):
    """Kruskal in evidence order: no component has two cores from one agent."""
    lookup = {}
    for pair,(since,rows) in sorted(links.items(),key=lambda item:(item[1][0],item[0])):
        left,right = pair
        a,b = lookup.get(left),lookup.get(right)
        tracks = {left,right}
        edges = {pair:rows}
        for old in (a,b):
            if old:
                tracks.update(old['tracks'])
                edges.update(old['edges'])
        if len({k[0] for k in tracks}) != len(tracks):
            continue
        # A third agent cannot bridge spatially inconsistent uses of one
        # local handle, even if the two individual links look reasonable.
        def agrees(old, side, key):
            if not old:
                return True
            return any(_continuous(getattr(w,side),p) for w in rows
                       for group in old['edges'].values() for v in group
                       for p in (v.left,v.right) if p.key==key)
        if not (agrees(a,'left',left) and agrees(b,'right',right)):
            continue
        if a is not None and a is b:
            a['edges'][pair] = rows
            continue
        candidates = [(since,_identifier(pair))]
        candidates.extend((old['since'],old['id']) for old in (a,b) if old)
        born,uid = min(candidates)
        obj = dict(id=uid,since=born,edges=edges,tracks=tracks)
        for k in tracks:
            lookup[k] = obj
    return {obj['id']:obj for obj in lookup.values()}


def _anchors(obj):
    points = defaultdict(dict)
    for group in obj['edges'].values():
        for w in group:
            for p in (w.left,w.right):
                points[p.key][p.frame] = p
    return points


def _composition(a, b, observations):
    """Two independent cross-agent links can name parts of one object.

    Both agents must explicitly group the handles together. On at least
    one agent two views must also see contact. A distinct named owner in
    a supporting view vetoes the join. Missing owners are not votes.
    """
    common = {k[0] for k in a} & {k[0] for k in b}
    if len(common) < 2:
        return []
    contact, proof = False, []
    for robot in sorted(common):
        x,y = (next(k for k in tracks if k[0]==robot) for tracks in (a,b))
        together, touching = [], []
        for frame in sorted(a[x].keys() | b[y].keys()):
            u,v = (observations[frame].get(k[2]) for k in (x,y))
            if u is None or v is None or u.owner is None or v.owner is None:
                continue
            if u.owner != v.owner:
                return []
            if u.dino @ v.dino < .80:
                continue
            together.append(frame)
            if _contact(u,v,.06):
                touching.append(u)
        if not together:
            return []
        contact |= any(_motion(i,j) for i,j in combinations(touching,2))
        proof.append(dict(robot=robot,parts=[x[2],y[2]],frames=together,
                          contact=[p.frame for p in touching]))
    return proof if contact else []


def _compose(groups, observations):
    # Mutual unique joins only. No transitive closure over co-ownership.
    roots = {uid:_anchors(obj) for uid,obj in groups.items()}
    choices = defaultdict(list)
    for a,b in combinations(roots,2):
        proof = _composition(roots[a],roots[b],observations)
        if proof:
            choices[a].append((b,proof))
            choices[b].append((a,proof))
    for a in sorted(choices,key=lambda k:(groups[k]['since'],k)):
        if a not in groups or len(choices[a]) != 1:
            continue
        b,proof = choices[a][0]
        if len(choices[b]) != 1:
            continue
        other = groups.pop(b)
        groups[a]['tracks'].update(other['tracks'])
        groups[a]['edges'].update(other['edges'])
        groups[a]['composition'] = dict(alias=b,proof=proof)


def _satellites(cores, observations):
    """Local child parts: require repeated co-grouping AND surface contact.

    A satellite cannot bridge two independently confirmed cores. No child
    ever relays support onward. Keep the ambiguous ones local.
    """
    occupied = {k for obj in cores.values() for k in obj['tracks']}
    claims = defaultdict(dict)
    for uid,obj in cores.items():
        for key,frames in _anchors(obj).items():
            candidates = defaultdict(list)
            for root in frames.values():
                if root.owner is None:
                    continue
                for p in observations[root.frame].values():
                    if p.key in occupied or p.owner != root.owner:
                        continue
                    if p.dino @ root.dino < .80 or not _contact(p,root,.06):
                        continue
                    candidates[p.key].append(p)
            for child,rows in candidates.items():
                if any(_motion(x,y) and _continuous(x,y) for x,y in combinations(rows,2)):
                    claims[child][uid] = {p.frame:p for p in rows}
    return {child:next(iter(group.items())) for child,group in claims.items() if len(group)==1}


def _export(groups, observations, extend, satellites=False):
    if extend:
        _compose(groups,observations)
    extra = _satellites(groups,observations) if satellites else {}
    output = []
    for uid,obj in groups.items():
        anchors = _anchors(obj)
        for key,(parent,frames) in extra.items():
            if parent == uid:
                anchors[key] = frames
        members = [dict(robot=p.key[0],frame=p.frame,part=p.key[2])
                   for key in sorted(anchors) for p in anchors[key].values()]
        proof = [dict(pair=[list(k) for k in pair], checks=[w.check for w in rows if not w.revisit],
                      ranked=[w.check for w in rows if w.ranked],
                      revisits=[[w.left.frame,w.right.frame] for w in rows if w.revisit])
                 for pair,rows in obj['edges'].items()]
        output.append(dict(id=uid, since=obj['since'], members=members, links=proof,
                           composition=obj.get('composition'),
                           checks=sorted({n for e in proof for n in e['checks']})))
    return sorted(output,key=lambda obj:(obj['since'],obj['id']))


def _revisit(witness, tracks, observations, times):
    """Test the SAME two handles in older views, never register a new camera.

    Only the requesting time is used as the release cut; both source memories
    and final alignment remain retrospective privileges of this diagnostic.
    """
    cutoff = max(times[witness.left.frame],times[witness.right.frame])

    def alternatives(p):
        earlier = (o for o in tracks[p.key] if times[o.frame] <= cutoff and _motion(p,o))
        # Bound this expensive recovery even for very long wall tracks.
        return [o for o in sorted(earlier,key=lambda o:(-times[o.frame],o.frame))[:3]
                if _continuous(o,p)]

    for a in alternatives(witness.left):
        for b in alternatives(witness.right):
            score = _agreement(a,b)
            if not score:
                continue
            # A neighboring part in EITHER image must not explain the
            # measurements equally well. Owner labels do not waive this test.
            if any(_agreement(other,b) > score-.06 for other in observations[a.frame].values()
                   if other is not a):
                continue
            if any(_agreement(a,other) > score-.06 for other in observations[b.frame].values()
                   if other is not b):
                continue
            return Witness(a,b,witness.check,witness.available,score,False,True)
    return None


def _recall(verified, assigned, frames, observations):
    """Only both-unclaimed tracks can be recovered. Never rewrite a core."""
    tracks = defaultdict(list)
    for parts in observations.values():
        for p in parts.values():
            tracks[p.key].append(p)
    times = {key:f['time'] for key,f in frames.items()}
    occupied = {k for obj in assigned.values() for k in obj['tracks']}
    out = {}
    for pair,rows in verified.items():
        if occupied.intersection(pair):
            continue
        for w in sorted(rows,key=lambda w:(w.available,w.check)):
            other = _revisit(w,tracks,observations,times)
            if other:
                out[pair] = w.available,[w,other]
                break
    return out


class IdentityMemory:
    """One recording. Retain the source of each link, never rewrite local IDs.

    replace() handles a new, revised or rejected check. revise() moves the
    changed cameras and re-tests only incident measurements. Snapshot rebuilds
    the partition from surviving certificates, so a link can be withdrawn
    without deleting measurements or permanently unioning local tracks.
    """

    def __init__(self):
        self.frames = {}
        self.observations = {}
        self.events = {}
        self.incident = defaultdict(set)
        self.evidence = {}

    def revise(self, frame):
        key = frame['id']
        self.frames[key] = frame
        self.observations[key] = _observe(frame)
        for n in sorted(self.incident[key]):
            self._evaluate(self.events[n])

    def replace(self, event):
        n = event['check']
        if n in self.events:
            for k in ('q','t'):
                self.incident[self.events[n][k]].discard(n)
        self.events[n] = event
        for k in ('q','t'):
            self.incident[event[k]].add(n)
        self._evaluate(event)

    def _evaluate(self, event):
        n = event['check']
        self.evidence.pop(n,None)
        if event['state'] not in ('confirmed','later'):
            return
        a,b = (self.frames[event[k]] for k in ('q','t'))
        if (a['robot']==b['robot'] or a['component']!=b['component']
                or a['feature_space']!=b['feature_space']):
            return
        self.evidence[n] = _matches(event,self.observations[a['id']],self.observations[b['id']])

    def snapshot(self, through=None, *, recall=False):
        direct,verified = defaultdict(list),defaultdict(list)
        for n in sorted(self.evidence):
            if through is not None and self.events[n]['available'] > through:
                continue
            for source,table in zip(self.evidence[n],(direct,verified)):
                for w in source:
                    table[w.key].append(w)
        def resolve(seeded):
            return {key:link for key,rows in verified.items()
                    if (link:=_corroborate(rows,seeded)) is not None}
        passed = resolve(False)
        cores = _components(passed)
        confirmed = _export(cores,self.observations,True)
        variants = {}
        if recall:
            more = _recall(verified,cores,self.frames,self.observations)
            variants['memory'] = confirmed + _export(_components(more),self.observations,True)
        once = {key:(min(w.available for w in rows),rows) for key,rows in direct.items()}
        return dict(control=_export(_components(once),self.observations,False),
                    seeded=_export(_components(resolve(True)),self.observations,True),
                    unilateral=_export(_components(passed),self.observations,True,satellites=True),
                    entities=confirmed, **variants,
                    stats=dict(direct=sum(map(len,direct.values())), hypotheses=len(direct),
                               reciprocal=sum(map(len,verified.values())), candidates=len(verified)))


def infer(frames, events):
    memory = IdentityMemory()
    for frame in frames.values():
        memory.revise(frame)
    for event in events:
        if event['state'] not in ('confirmed','later'):
            continue
        memory.replace(event)
    return memory.snapshot(recall=True)

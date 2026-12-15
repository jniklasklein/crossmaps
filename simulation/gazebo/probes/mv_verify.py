"""Two-view object submap verifier, independent of reference and survey labels."""
from itertools import combinations
import numpy as np
from concurrent.futures import ThreadPoolExecutor

from challenge_history import displacement, agrees
from collab_material_evidence import contradiction
from mv_objects import build, decode, encode, ev, match, refit, windows, BASELINE
from terminal_active_witness import _prepare, _compare

REPLY = 256  # enough for two uint32 indices, a 4x4 float64 pose and counters


def local(frames, max_windows=16, stops=False):
    # No messages. Try at most 16 windows by default, spread over the visit.
    pairs = list(windows(frames,stops=stops))
    selected = np.linspace(0,len(pairs)-1,min(len(pairs),max_windows),dtype=int)
    out = []
    for k in selected[::-1]:
        a,b,raw = pairs[k]
        T = refit(a,b)
        if T is None or np.linalg.norm(T[:3,3])<BASELINE:
            continue
        out.append(build(a,b,T))
    return out


def rank(sub):
    # Prioritize distinct stable tracks, then translation up to a metre.
    return (sum(t.counts==2 for t in sub.tracks),min(1.,np.linalg.norm(sub.step[:3,3])))


def adaptive(frames):
    """Prefer measured revisits across pauses; fall back locally, before contact."""
    revisits = local(frames,stops=True)
    if revisits:
        return revisits, 'settled'
    return local(frames), 'recent'


def affinity(a,b):
    # Compare track means, no remote motion prior.
    if not a.tracks or not b.tracks:
        return 0.
    A,B = (np.stack([t.descriptor for t in s.tracks]) for s in (a,b))
    sim = A@B.T
    i,j = np.arange(len(A)),sim.argmax(axis=1)
    mutual = sim.argmax(axis=0)[j]==i
    return sum(sorted(sim[i,j][mutual],reverse=True)[:4])


def association(a,b,T):
    links = list(match(a.tracks,b.tracks,T))
    stable = [(i,j) for _,i,j in links if a.tracks[i].counts==b.tracks[j].counts==2]
    spread = 0.
    for i,j in stable:
        for _,k,l in links:
            distances = [np.linalg.norm(s.tracks[u].points.mean(0)-s.tracks[v].points.mean(0))
                         for s,u,v in ((a,i,k),(b,j,l))]
            spread = max(spread,min(distances))
    return dict(matches=len(links),stable=len(stable),spread_m=float(spread))


def measure(a,b,check):
    # All four cross-view measurements include the latest pair. Map the
    # others into that pair's camera origins using each local submap step.
    fits = {}
    veto = False
    support = []
    for i in (1,0):
        for j in (1,0):
            x,y = a.frames[i],b.frames[j]
            T = check(x['id'],y['id'])
            if T is None:
                if i==j==1:
                    return None
                continue
            veto |= bool(contradiction(y,x,T))
            for u,v,t in ((x,y,T),(y,x,np.linalg.inv(T))):
                stats = _compare(_prepare(u),v,t)
                support.append(stats['agreeing']/max(1,stats['observed']))
            fits[i,j] = (b.step if j==0 else np.eye(4)) @ T @ (
                np.linalg.inv(a.step) if i==0 else np.eye(4))
    T = fits[1,1]
    stats = association(a,b,T)
    residual = np.max([(0.,0.)]+[displacement(p,q) for p,q in combinations(fits.values(),2)],axis=0)
    return dict(ids=[[f['id'] for f in s.frames] for s in (a,b)],
                shift=[float(np.linalg.norm(s.step[:3,3])) for s in (a,b)],
                T=T.tolist(), residual=residual.tolist(), fits=len(fits),
                veto=veto, consistent=bool(agrees(*residual)), photo=min(support), **stats)


def permits(row):
    # 3 corners cover both exposures of both robots; require an actual
    # opposing pair, never extrapolate from a single viewpoint.
    geometry = row['fits']>=3 and row['consistent'] and not row['veto']
    tracked = geometry and row['stable']>=1
    return dict(geometry=geometry,tracked=tracked,photo=tracked and row['photo']>=.85,
                graph=tracked and row['spread_m']>=.5)


def decide(sender,receiver,cap,checks=None):
    # One-way archive. Charge every transmitted byte, even on failure.
    # No access to full-resolution sender views in the receiver.
    received = []
    cost = 0
    for sub in sorted(sender,key=rank,reverse=True):
        payload = encode(sub)
        if cost+len(payload)+4+REPLY<=cap:
            received.append(decode(payload))
            cost += len(payload)+4
    if received:
        cost += REPLY
    frames = {f['id']:f for s in received+receiver for f in s.frames}
    checks = {} if checks is None else checks
    def check(i,j):
        if (i,j) not in checks:
            checks[i,j] = refit(frames[i],frames[j])
        return checks[i,j]
    pairs = [(x,y) for x in received for y in receiver]
    pairs.sort(key=lambda p:affinity(*p),reverse=True)
    anchors = dict.fromkeys((x.frames[1]['id'],y.frames[1]['id']) for x,y in pairs[:8])
    if len(anchors)>1:
        with ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(lambda p:check(*p),anchors))
    records = []
    choices = dict(geometry=None,tracked=None,graph=None,photo=None)
    for x,y in pairs[:8]:
        row = measure(x,y,check)
        if row is None:
            continue
        for key,passed in permits(row).items():
            if passed and choices[key] is None:
                choices[key] = len(records)
        records.append(row)
    return dict(local=[len(sender),len(receiver)],packets=len(received),bytes=cost,
                cap=cap,attempts=min(len(pairs),8),picks=choices,records=records)

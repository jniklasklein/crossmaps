"""Shared-link replay, not live consensus. Original capture order and clocks.

Every query ranks only earlier captures. Reuse lossless packets within a
directed link and one run. All traffic is unicast. The single FIFO models
bytes, fragmentation, serialization and RPC dependencies only (no loss,
MAC, compute cost or propagation). Correctness is joined after scheduling.
"""
import argparse
from collections import defaultdict, deque, Counter
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache, partial
import hashlib
import json
import math
from pathlib import Path
import zlib

import cv2
import numpy as np

from terminal_eval import (APP, CACHE, read_grid, jobs, promote, context, sha, grade,
                           error, MajorityHistory, Depth, VERIFY, worker_settings)
from collab_geometry import depth_points, verify_rgbd
from collab_retrieval_exchange import (_FRAGMENT, _HEADER, _RESULT, _GlobalIndex,
                                      _encode_evidence, _decode_evidence)
from collab_scene_context import _nodes, _Node, _conflicts, _distributed
from maze_context_depth import STRIDE, MIN_TILES

RATES = (100_000, 500_000, 1_000_000, 5_000_000)
MODES = ('push','raw','pair','pull','split','fleet2','mutual',
         'gray_split','gray_fleet2','gray_mutual')
DEADLINE = 120.


def encode(value):
    return json.dumps(value, separators=(',',':'), allow_nan=False).encode()


def gray_packet(frame):
    """Lossless for THIS verifier only; the graph still uses colour at each owner."""
    gray = cv2.cvtColor(frame['rgb'],cv2.COLOR_BGR2GRAY)
    mm = np.rint(frame['depth']*1000.).astype(np.uint16)
    if not np.array_equal(frame['depth'],mm.astype(np.float32)*.001):
        raise ValueError('Input was not exactly millimetre-coded')
    images = []
    for array in (gray,mm):
        ok,blob = cv2.imencode('.png',array,[cv2.IMWRITE_PNG_COMPRESSION,3])
        if not ok:
            raise RuntimeError('PNG encoding failed')
        images.append(blob.tobytes())
    header = {k:frame[k] for k in ('id','robot_id','source_id','session_id','stamp_ns','calibration_id')}
    header.update(K=frame['K'].tolist(),T_local_camera=frame['T_local_camera'].tolist())
    return encode([header,len(images[0])])+b'\n'+b''.join(images)


def gray_frame(packet):
    header,data = packet.split(b'\n',1)
    frame,n = json.loads(header)
    mono,depth = [cv2.imdecode(np.frombuffer(x,np.uint8),cv2.IMREAD_UNCHANGED)
                  for x in (data[:n],data[n:])]
    frame.update(rgb=cv2.cvtColor(mono,cv2.COLOR_GRAY2BGR),depth=depth.astype(np.float32)*.001,
                 K=np.array(frame['K']),T_local_camera=np.array(frame['T_local_camera']))
    return frame


def verify_gray(frames,grid,sizes,workers):
    """Rerun the fixed verifier on decoded peer evidence for every scheduled job."""
    decoded,local = {},{}
    for frame in frames:
        key = frame['id']
        local[key] = frame
        packet = gray_packet(frame)
        sizes[key]['gray'] = len(packet)
        peer = decoded[key] = gray_frame(packet)
        if (any(not np.array_equal(peer[k],frame[k]) for k in ('K','depth','T_local_camera'))
                or not np.array_equal(cv2.cvtColor(frame['rgb'],cv2.COLOR_BGR2GRAY),
                                      cv2.cvtColor(peer['rgb'],cv2.COLOR_BGR2GRAY))):
            raise ValueError('Different thumbnail input or geometry')
    schedule = jobs(frames)

    def check(pair):
        q,t = pair
        observed = verify_rgbd(local[q],decoded[t],**VERIFY)
        native = grid[pair]
        fields = ['ok','reason']
        if native['ok']:
            fields += ['T_target_source','translation_sigma','rotation_sigma']
        if any(not np.array_equal(observed[k],native[k]) for k in fields):
            raise ValueError(f'Gray transport changed verification: {pair}')
    with worker_settings(len(frames)*2),ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(check,schedule))
    return len(schedule)


def pack(frame, sparse=True):
    """Send only eligible part ownership, 3D points and optional source rays.

    Each observer tests projected *incoming* samples against its own native
    image and eroded depth, never against a sparse target or a missing ray.
    No DINO edge acceptance or abstention test in the combined policy.
    """
    nodes = list(_nodes(frame))
    points = np.concatenate([n.points for n in nodes]) if nodes else np.empty((0,3))
    # Preserve coordinates exactly, including possible float64 inputs.
    fmt = '<f4' if np.array_equal(points,points.astype('<f4')) else '<f8'
    header = dict(parts=[(n.owner,len(n.points)) for n in nodes], fmt=fmt)
    items = [points.astype(fmt).tobytes()]
    if sparse:
        k,depth = frame['K'],frame['depth']
        if depth.dtype!=np.float32 or frame['rgb'].dtype!=np.uint8:
            raise ValueError('Expected native float32 depth and uint8 colour')
        header.update(shape=depth.shape,K=k.tolist(),pose=frame['T_local_camera'].tolist())
        u,v = source_pixels(points,depth.shape,k)
        items += [frame['rgb'][v,u].tobytes()]
        items += [depth[v+y,u+x].astype('<f4').tobytes() for x,y in RAYS]
        items += [depth[::STRIDE,::STRIDE].astype('<f4').tobytes()]
    return zlib.compress(encode(header)+b'\n'+b''.join(items),level=1)


RAYS = ((0,0),(-2,0),(2,0),(0,-2),(0,2))


def source_pixels(points,shape,k):
    h,w = shape
    u,v = np.rint(points[:,:2]*[k[0,0],k[1,1]]/points[:,2:] + k[:2,2]).astype(int).T
    return u.clip(2,w-3),v.clip(2,h-3)


def unpack(packet):
    head,data = zlib.decompress(packet).split(b'\n',1)
    info = json.loads(head)
    pos = 0

    def take(fmt,shape):
        nonlocal pos
        values = np.frombuffer(data,fmt,math.prod(shape),pos).reshape(shape)
        pos += values.nbytes
        return values

    n = sum(length for _,length in info['parts'])
    p = take(info['fmt'],(n,3)).astype(np.float64)
    parts = []
    offset = 0
    for key,count in info['parts']:
        points = p[offset:offset+count]
        parts.append(_Node(key,points,np.percentile(points,50,axis=0)))
        offset += count
    out = dict(parts=parts)
    if 'shape' in info:
        k = np.array(info['K'])
        h,w = info['shape']
        u,v = source_pixels(p,(h,w),k)
        depth = np.zeros((h,w),np.float32)
        rgb = np.zeros((h,w,3),np.uint8)
        rgb[v,u] = take('u1',(n,3))
        for x,y in RAYS:
            depth[v+y,u+x] = take('<f4',(n,))
        depth[::STRIDE,::STRIDE] = take('<f4',depth[::STRIDE,::STRIDE].shape)
        out.update(K=k,depth=depth,rgb=rgb,T_local_camera=np.array(info['pose']))
    if pos!=len(data):
        raise ValueError('Trailing bytes')
    return out


def split_pair(a,b,from_a,from_b,pose):
    """B sends back count and one bit per incoming part, not B's image."""
    inv = np.linalg.inv(pose)
    left,na = _conflicts(from_a['parts'],from_a,b,pose)
    right,nb = _conflicts(from_b['parts'],from_b,a,inv)
    centres = [n.center for n,_ in left]
    centres.extend(inv[:3,:3] @ n.center + inv[:3,3] for n,_ in right)
    owners = [(s,n.owner) for s,rows in enumerate((left,right)) for n,_ in rows]
    return _distributed(centres,owners),na+nb,len(centres)


def verify_split(frames,grid):
    """Check compact codec and distributed decisions against full reference."""
    reference = context(frames,grid)
    ids = [f['id'] for f in frames]
    positions = {key:i for i,key in enumerate(ids)}
    data = dict(zip(ids,frames))
    packets = {k:pack(f) for k,f in data.items()}
    unpacked = lru_cache(maxsize=12)(lambda k:unpack(packets[k]))
    depth = Depth(frames)
    history = MajorityHistory(frames)
    for i,k in enumerate(ids):
        row = unpacked(k)
        pose = row['T_local_camera']
        raw = depth_points(row['depth'],row['K'],stride=STRIDE)[0]
        cloud = raw @ pose[:3,:3].T + pose[:3,3]
        if (not np.array_equal(cloud,depth.clouds[i])
                or not np.array_equal(pose,depth.poses[i])
                or len(row['parts'])!=len(history._local(k))):
            raise ValueError('Different sparse cloud, pose or node count')
        # Subsequent projections use only sender-reconstructed points;
        # the dense eroded target stays at its owner in both directions.
        depth.clouds[i] = cloud
    plans = {}
    for q,t in reference:
        a,b = positions[q],positions[t]
        transform = grid[q,t]['T_target_source']
        relation = depth.poses[b] @ transform @ np.linalg.inv(depth.poses[a])
        src,dst = depth.bank(a,a),depth.bank(b,a)
        tiles = [depth.project(src,dst,relation),depth.project(dst,src,np.linalg.inv(relation))]

        def bundle(k,bank):
            # Include all eligible local views, not just those the judge used.
            neighborhood = {key for key,_ in history._neighborhood(k,a)}
            return sorted(neighborhood.union(ids[i] for i in bank),key=positions.get)

        source,target = bundle(q,src),bundle(t,dst)
        direct,tested,_ = split_pair(data[q],data[t],unpacked(q),unpacked(t),transform)
        scene = direct
        # Both endpoints derive identical ordering from packet poses, prior
        # chronological IDs and eligible patch counts. No labels or scores.
        flags = 0
        extra = 0
        for i,j,pose in [(q,t,transform),*history._select(q,t,relation,a)]:
            if i not in source or j not in target:
                raise ValueError('Not covered by local bundles')
            flags += 4+(len(unpacked(i)['parts'])+7)//8
            if (i,j)!=(q,t) and not scene:
                extra += 1
                veto,seen,bad = split_pair(data[i],data[j],unpacked(i),unpacked(j),pose)
                scene = veto and 2*bad>seen
        blocked = max(tiles)>=MIN_TILES
        if reference[q,t]!=dict(pair=direct,scene=scene,depth=blocked,union=scene or blocked,
                                tiles=tiles,extra=extra,tested=tested):
            raise ValueError('Different compact decision')
        plans[q,t] = dict(source=source,target=target,flags=flags)
    sizes = {}
    for k,f in data.items():
        native = _encode_evidence(f)
        received = _decode_evidence(native)
        if not all(np.array_equal(received[p],f[p],equal_nan=True)
                   for p in ('rgb','depth','K','T_local_camera')):
            raise ValueError('Lossy evidence')
        sizes[k] = dict(image=len(native),parts=len(pack(f,False)),sparse=len(packets[k]))
    unpacked.cache_clear()
    return reference,plans,sizes



def queries(frames):
    """Fixed causal ranks. Archive receives serialized descriptor and prefix ID."""
    banks = defaultdict(_GlobalIndex)
    plans = []
    observed = {}
    scheduled = []
    for frame in frames:
        robot,q = frame['robot_id'],frame['id']
        banks[robot].add(frame)
        descriptor = banks[robot].encode(q)
        remote = _GlobalIndex()
        if remote.add_encoded(descriptor)!=q:
            raise ValueError('Mislabeled descriptor')
        choices,reverse,reply_cost = {},set(),{}
        for peer,bank in sorted(banks.items()):
            if peer!=robot:
                rows = remote.rank(q,bank,'global')[:2]
                choices[peer] = rows
                scheduled.extend((q,t) for t,_ in rows)
                reply_cost[peer] = 0
                for t,_ in rows:
                    summary = bank.encode(t)
                    reply_cost[peer] += 4+len(summary)
                    local = _GlobalIndex()
                    if local.add_encoded(summary)!=t:
                        raise ValueError('Mislabeled reverse descriptor')
                    if q in {k for k,_ in local.rank(t,banks[robot],'global')[:2]}:
                        reverse.add(t)
        plans.append((frame['arrival_s'],robot,q,len(descriptor),choices,dict(observed),
                      reverse,reply_cost))
        observed[robot] = q
    if scheduled!=jobs(frames):
        raise ValueError('Different top-two schedules')
    return plans


class FIFO:
    """Size-only equivalent to _Radio with no interruptions, cap or early stop."""
    def __init__(self,bps):
        self.rate = bps/8.
        self.free = 0.
        self.by_kind = Counter()
        self.by_sender = Counter()
        self.messages = 0
        self.queue = deque()

    def send(self,now,sender,kind,key,size,done):
        payload = 4+len(encode([kind,sender,key]))+size
        wire = payload + _HEADER*math.ceil(payload/_FRAGMENT)
        self.by_kind[kind] += wire
        self.by_sender[sender] += wire
        self.messages += 1
        self.free = max(self.free,now) + wire/self.rate
        self.queue.append((self.free,done))

    def advance(self,until):
        while self.queue and self.queue[0][0]<=until:
            when,done = self.queue.popleft()
            if done:
                done(when)


def barrier(n,done):
    if n<=0:
        raise ValueError('Expected at least one dependency')

    def complete(now):
        nonlocal n
        n -= 1
        if n==0:
            done(now)
        if n<0:
            raise ValueError('Duplicate delivery')
    return complete


class Exchange:
    """All caches are per receiver, cleared between arms, sizes and rates."""
    def __init__(self,frames,mode,rate,context,plans,sizes):
        self.radio = FIFO(rate)
        self.rovers = {f['robot_id'] for f in frames}
        self.owner = {f['id']:f['robot_id'] for f in frames}
        self.sizes = sizes
        self.mode = mode.removeprefix('gray_')
        self.image = 'gray' if mode.startswith('gray_') else 'image'
        self.context = context
        self.plans = plans
        self.waiting = defaultdict(list)
        self.pending = set()
        self.cache = set()
        self.promised = set()
        self.checks = {}
        self.expect = set()

    def deliver(self,asset,now):
        self.cache.add(asset)
        self.pending.discard(asset)
        for callback in self.waiting.pop(asset,[]):
            callback(now)

    def request(self,now,peer,key,kind,done):
        asset = (peer,key,kind)
        if asset in self.cache:
            done(now)
            return
        self.waiting[asset].append(done)
        if asset in self.pending:
            return
        self.pending.add(asset)
        send = partial(self.radio.send,sender=self.owner[key],kind=kind,key=key,
                       size=self.sizes[key][kind],done=partial(self.deliver,asset))
        self.radio.send(now,peer,'get_'+kind,key,0,send)

    def compact(self,receiver,keys):
        # FIFO and reliable delivery guarantee any earlier reference has
        # arrived by the time the recipient sees this dependent message.
        # Per-frame role flags distinguish the selected source cloud bank
        # from other neighbors. Anchor and prefix ID travel in the request.
        size = len(encode(keys))+len(keys)
        for key in keys:
            if (receiver,key) not in self.promised:
                self.promised.add((receiver,key))
                size += 4+self.sizes[key]['sparse']
        return size

    def complete(self,pair,now):
        if pair in self.checks:
            raise ValueError('Duplicate check')
        self.checks[pair] = now
        self.radio.send(now,self.owner[pair[0]],'report',pair,_RESULT.size,None)

    def verified(self,pair,now):
        # A failed check terminates here: it never purchases a neighborhood.
        q,t = pair
        a,b = self.owner[q],self.owner[t]
        done = partial(self.complete,pair)
        if self.mode in ('push','raw') or pair not in self.context:
            return done(now)
        if self.mode=='pair':
            return self.request(now,a,t,'parts',done)
        plan = self.plans[pair]
        if self.mode=='pull':
            # Ask the archive for a manifest anchored on t, through q.
            def manifest(when):
                ready = barrier(len(plan['target'])*2,done)
                for k in plan['target']:
                    self.request(when,a,k,'image',ready)
                    self.request(when,a,k,'parts',ready)
            response = partial(self.radio.send,sender=b,kind='manifest',key=pair,
                               size=len(encode(plan['target'])),done=manifest)
            return self.radio.send(now,a,'neighborhood',pair,8,response)

        def reply(when):
            size = self.compact(a,plan['target'])+plan['flags']+4
            self.radio.send(when,b,'sparse_reply',pair,size,done)
        # 16 native doubles for pose and 8 bytes for common capture cutoff.
        size = self.compact(b,plan['source']) + 16*8 + 8
        self.radio.send(now,a,'sparse_request',pair,size,reply)

    def observe(self,now,a,q,length,choices,prefix,reverse,reply_cost):
        self.radio.advance(now)
        if self.mode=='push':
            for b in sorted(self.rovers-{a}):
                payload = length+8+self.sizes[q]['image']+self.sizes[q]['parts']
                self.radio.send(now,a,'replica',q,payload,
                                partial(self.deliver,(b,q,'replica')))
            for b,targets in choices.items():
                for t,_ in targets:
                    self.expect.add((q,t))
                    key = (a,prefix[b],'replica')
                    if key in self.cache:
                        self.verified((q,t),now)
                    else:
                        self.waiting[key].append(partial(self.verified,(q,t)))
            return
        if not choices:
            return

        def submit(when):
            ranked = [row for targets in choices.values() for row in targets]
            if self.mode in ('fleet2','mutual'):
                ranked = sorted(ranked,key=lambda p:(-p[1],p[0]))[:2]
            if self.mode=='mutual':
                ranked = [(t,s) for t,s in ranked if t in reverse]
            for t,_ in ranked:
                self.expect.add((q,t))
                self.request(when,a,t,self.image,partial(self.verified,(q,t)))
        ready = barrier(len(choices),submit)
        for b,targets in choices.items():
            additional = reply_cost[b] if self.mode=='mutual' else 0
            answer = partial(self.radio.send,sender=b,kind='choices',key=q,
                             size=len(encode(targets))+additional,done=ready)
            self.radio.send(now,a,'query',q,length+8,answer)

    def run(self,schedule):
        for observation in schedule:
            self.observe(*observation)
        self.radio.advance(math.inf)
        if self.waiting or self.pending or set(self.checks)!=self.expect:
            raise ValueError('Not all scheduled checks received')
        return dict(total_bytes=sum(self.radio.by_kind.values()),
                    by_kind=dict(self.radio.by_kind),by_sender=dict(self.radio.by_sender),
                    messages=self.radio.messages,drain_s=round(self.radio.free,3),
                    scheduled=len(self.expect),ready_120=sum(t<=DEADLINE for t in self.checks.values()))



def replay(frames,grid,veto,plans,sizes,rates=RATES,modes=MODES):
    """Build wire and local activation traces before any truth is loaded."""
    robots = sorted({f['robot_id'] for f in frames})
    owner = {f['id']:f['robot_id'] for f in frames}
    rows = []

    @lru_cache(None)
    def decide(lane,checks,guard):
        trials = [dict(f) for f in frames if f['robot_id'] in lane]
        after = {p:dict(grid[p],ok=False,reason='withheld') if veto.get(p,{}).get(guard)
                 else grid[p] for p in checks}
        return promote(trials,after,checks)

    for n in range(2,len(robots)+1):
        bank = [f for f in frames if f['robot_id'] in robots[:n]]
        schedule = queries(bank)
        for rate in rates:
            for mode in modes:
                arm = Exchange(bank,mode,rate,veto,plans,sizes)
                row = arm.run(schedule)
                guard = mode if mode in ('raw','pair') else 'union'
                lanes = defaultdict(list)
                for q,t in arm.checks:
                    lanes[owner[q],owner[t]].append((q,t))
                events = []
                for lane,checks in lanes.items():
                    event = decide(lane,tuple(checks),guard)
                    if event:
                        index,active = event
                        at = arm.checks[checks[index-1]]
                        if any(p not in checks[:index] or veto[p].get(guard) for p in active):
                            raise ValueError('Premature or blocked confirmation')
                        events.append(dict(lane=lane,time_s=at,active=active))
                eligible = {p:t for p,t in arm.checks.items() if p in veto and not veto[p].get(guard)}
                rows.append(dict(row,n=n,bps=rate,mode=mode,guard=guard,events=events,eligible=eligible))
    return rows


def judge(rows,frames,grid,labels):
    poses = {key:f['T_world_camera'] for key,f in labels.items()}
    correct = {(q,t) for (q,t),fit in grid.items() if fit['ok'] and
               grade(error(fit['T_target_source'],np.linalg.inv(poses[t]) @ poses[q]))}
    idx = {f['id']:i for i,f in enumerate(frames)}
    results = []
    for row in rows:
        eligible = row.pop('eligible')
        events = sorted(row.pop('events'),key=lambda e:e['time_s'])
        groups = {}
        connected = None
        first = []
        for event in events:
            ok = all(p in correct for p in event['active'])
            if ok:
                # A retrospective connectivity diagnostic, not information
                # available to either robot and not distributed consensus.
                a,b = event['lane']
                team = groups.get(a,{a}) | groups.get(b,{b})
                for robot in team:
                    groups[robot] = team
                if len(team)==row['n'] and connected is None:
                    connected = round(event['time_s'],3)
            first.append(dict(lane=event['lane'],time_s=round(event['time_s'],3),
                              correct=ok,active=[[idx[a],idx[b]] for a,b in event['active']]))

        def by(cutoff):
            fits = {p for p,t in eligible.items() if t<=cutoff}
            good = fits & correct
            confirmed = [e for e,u in zip(first,events) if u['time_s']<=cutoff]
            return dict(correct_fits=len(good),wrong_fits=len(fits-good),
                        correct_queries=len({q for q,t in good}),
                        correct_first=sum(e['correct'] for e in confirmed),
                        wrong_first=sum(not e['correct'] for e in confirmed))

        results.append(dict(row,by_120=by(DEADLINE),final=by(math.inf),first=first,
                            correct_undirected_connected_s=connected))
    return results


def run(folder,out,workers=4):
    import terminal_data
    if out.exists():
        raise FileExistsError(out)
    here = Path(__file__).parent

    def sources():
        paths = [Path(__file__),here/'terminal_eval.py',here/'terminal_data.py',
                 APP/'collab_retrieval_exchange.py',folder/CACHE,folder/'truth.json']
        hashes = {p.name:sha(p) for p in paths}
        features = [(p.name,sha(p)) for p in sorted((folder/'features').glob('*.npz'))]
        hashes['features'] = hashlib.sha256(json.dumps(features).encode()).hexdigest()
        return hashes

    receipt = sources()
    frames = terminal_data.load(folder)
    grid = read_grid(folder,frames)
    veto,plans,sizes = verify_split(frames,grid)
    print(len(veto),'full vs split decisions reproduced',flush=True)
    checked = verify_gray(frames,grid,sizes,workers)
    print(checked,'decoded grayscale checks reproduced',flush=True)
    rows = replay(frames,grid,veto,plans,sizes)
    results = judge(rows,frames,grid,terminal_data.truth(folder,frames))
    if sources()!=receipt:
        raise ValueError('Changed code, grid or truth during replay')
    report = dict(scope=__doc__,hashes=receipt,exact_split_passes=len(veto),
                  exact_gray_jobs=checked,results=results,
                  schedules='2 per peer, fleet2: 2 total, mutual: fleet2 plus reciprocal top 2',
                  gray='Native verifier rerun on PNG gray and millimetre depth; graph retains local BGR',
                  events='First local activations by arrival; report reply charged, not consensus',
                  deadline_s=DEADLINE,fragment=_FRAGMENT,header=_HEADER,
                  last_arrival_s=frames[-1]['arrival_s'],
                  payload_totals={key:sum(s[key] for s in sizes.values())
                                  for key in ('image','parts','sparse')})
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)
        stream.write('\n')
    for r in results:
        if r['bps']==5_000_000:
            print(r['n'],r['mode'],round(r['total_bytes']/1e6,2),r['drain_s'],
                  r['by_120']['correct_first'],r['final'],r['correct_undirected_connected_s'])


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    cv2.setNumThreads(1)
    run(**vars(parser.parse_args()))

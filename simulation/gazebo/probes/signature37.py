"""E37. Causal, per-subscriber semantic search; no labels or verifier output."""
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
import struct
import time

import numpy as np
import collab_scene_pipeline as pipe
from collab_object_retrieval import ObjectIndex, _decode, _graph_weights

# Same deterministic planes on every robot. Fixed eight-way buckets for FDE.
BITS, REPS, BINS, DIM = 192, 4, 8, 16
ROW = np.dtype([("bits","u1",24), ("xyz","<i2",3), ("q","u1"), ("owner","u1")])
ARMS = ("hash","rare","spatial","set","refine","reuse","image_cache")


@lru_cache(None)
def planes(dim):
    rng = np.random.default_rng(370001)
    return (rng.normal(size=(dim,BITS)).astype("f"),
            rng.normal(size=(REPS,dim,DIM+3)).astype("f"))


def encode(frame):
    """Scope track numbers to one observation; no persistent peer IDs needed."""
    full = pipe.encode(frame,"graph")
    rows = [r for r in _decode(full)[3] if r.dino is not None]
    x = np.stack([r.dino for r in rows]) if rows else np.empty((0,384),"f")
    directions, proj = planes(x.shape[1])
    signs = np.packbits(x @ directions >= 0,axis=1)
    packet = np.zeros(len(rows),dtype=ROW)
    packet["bits"] = signs
    ids = {}
    for j,r in enumerate(rows):
        packet["owner"][j] = ids.setdefault(r.track,len(ids))
        packet["q"][j] = round(255*r.quality)
        packet["xyz"][j] = np.clip(np.rint(r.center*1000),-32768,32767)
    # MUVERA-style asymmetric fixed-dimensional embedding. Query sums vs
    # document means; fill empty document cells by closest occupied bit cell.
    q = np.zeros((REPS,BINS,DIM),"f")
    doc = np.zeros_like(q)
    if rows:
        for i,p in enumerate(proj):
            z = x @ p
            b = (z[:,:3]>=0) @ np.array([1,2,4])
            np.add.at(q[i],b,z[:,3:])
            count = np.bincount(b,minlength=BINS)
            doc[i] = q[i]/np.maximum(count[:,None],1)
            live = np.flatnonzero(count)
            for k in np.flatnonzero(count==0):
                doc[i,k] = doc[i,min(live,key=lambda t:int(k^t).bit_count())]
    peak = float(np.max(np.abs(doc))) or 1.
    fixed = struct.pack("<f",peak)+np.rint(doc*127/peak).astype("i1").tobytes()
    # Type and count are in the application packet, frame ID in announcement.
    return full, struct.pack("<BB",1,len(rows))+packet.tobytes(),fixed,q.ravel()


def decode(packet):
    typ,n = struct.unpack_from("<BB",packet)
    if typ!=1 or n>24 or len(packet)!=2+ROW.itemsize*n:
        raise ValueError("Malformed angular summary")
    a=np.frombuffer(packet,dtype=ROW,offset=2)
    return (np.unpackbits(a["bits"],axis=1).astype("f")*2-1,
            a["xyz"]*.001,np.sqrt(a["q"]/255.),a["owner"])


def rank(query,bank):
    # Binary dot product equals BITS minus twice the Hamming distance.
    # Matrix implementation is an exact scan, not a sublinear lookup claim.
    a,xyz,qual,owners=query
    valid=[(fid,row) for fid,row in bank.items() if len(row[0])]
    if not valid or not len(a):
        return {k:[] for k in ARMS[:3]}
    start=np.cumsum([0]+[len(row[0]) for _,row in valid])
    bits=np.concatenate([row[0] for _,row in valid])
    sim=np.sin(np.pi/(2*BITS)*(a @ bits.T))
    common=(np.maximum.reduceat(sim,start[:-1],axis=1)>=.775).mean(axis=1)
    w=qual[:,None]*np.maximum((sim-.55)/.45,0)
    w*=np.concatenate([row[2] for _,row in valid])
    out={k:[] for k in ARMS[:3]}
    for (fid,(_,points,_,other)),i,j in zip(valid,start,start[1:]):
        values=w[:,i:j]
        for kind in ("hash","rare"):
            scores=values if kind=="hash" else values/(1+common[:,None])
            if not scores.max()>0:
                continue
            left,right=set(),set()
            pairs=[]
            for pos in np.argsort(-scores.ravel(),kind="stable"):
                u,v=divmod(int(pos),j-i)
                if scores[u,v]<=0: break
                if owners[u] in left or other[v] in right: continue
                left.add(owners[u]);right.add(other[v])
                pairs.append((u,v))
                if len(pairs)==6: break
            u,v=np.array(pairs).T
            votes=scores[u,v]
            out[kind].append((fid,float(votes.sum())))
            if kind=="rare":
                if len(pairs)>1:
                    votes=votes*_graph_weights(xyz[u],points[v])
                out["spatial"].append((fid,float(votes.sum())))
    return {k:[t for t,_ in sorted(rows,key=lambda x:(-x[1],x[0]))] for k,rows in out.items()}


def choose(order,cache):
    """Protect the first nomination; take the best cached alternative if possible."""
    if len(order)<2: return order[:]
    return [order[0],next((x for x in order[1:] if x in cache),order[1])]


def plan(frames):
    if len({f["feature_space_id"] for f in frames})!=1:
        raise ValueError("Mixed encoders")
    full,small,sets,images={},{},{},{}
    banks=defaultdict(dict)
    docs=defaultdict(dict)
    own=defaultdict(ObjectIndex)
    global_index=pipe.Directory("global")
    caches=defaultdict(set)
    refined=defaultdict(set)
    costs=defaultdict(int)
    orders={k:{} for k in ARMS}
    timings=defaultdict(float)
    ranks=defaultdict(list)
    for _,batch in groupby(frames,key=lambda f:f["arrival_s"]):
        now=list(batch)
        queries={}
        for f in now:
            a,key=f["robot_id"],f["id"]
            start=time.perf_counter()
            full[key],sk,doc,queries[key]=encode(f)
            small[key],sets[key]=len(sk),len(doc)
            banks[a][key]=decode(sk)
            docs[a][key]=np.frombuffer(doc,offset=4,dtype="i1").astype("f")*(struct.unpack_from("<f",doc)[0]/127)
            own[a].add_encoded(full[key])
            timings["encode_all"]+=time.perf_counter()-start
            packet=pipe.encode(f,"global")
            images[key]=len(packet)
            global_index.ingest(a,f["source_id"],packet)
        for f in now:
            a,q=f["robot_id"],f["id"]
            for b in sorted(banks):
                if a==b: continue
                start=time.perf_counter()
                order=rank(banks[a][q],banks[b])
                timings["hash_rare_spatial"]+=time.perf_counter()-start
                start=time.perf_counter()
                vals=np.stack(list(docs[b].values())) @ queries[q]
                order["set"]=[t for t,x in sorted(zip(docs[b],vals),key=lambda p:(-p[1],p[0])) if x>0]
                timings["set"]+=time.perf_counter()-start
                order["image_cache"]=[t for t,_ in global_index.indices[a].rank(q,global_index.indices[b],"global")]
                order["reuse"]=order["spatial"]
                # Pay for selected high-resolution object replies once per lane.
                start=time.perf_counter()
                detail=ObjectIndex()
                for t in order["spatial"][:16]:
                    if t not in refined[a,b]:
                        costs["requests"]+=pipe._nbytes("get",t,["objects"])
                        costs["detail"]+=pipe._nbytes("objects",t)+len(full[t])
                        refined[a,b].add(t)
                    detail.add_encoded(full[t])
                order["refine"]=[t for t,_ in own[a].rank(q,detail,"graph")]
                timings["refine_extra"]+=time.perf_counter()-start
                for arm in ARMS:
                    keys=order[arm]
                    seen=caches[arm,a,b]
                    pick=choose(keys,seen) if arm in ("reuse","refine","image_cache") else keys[:2]
                    seen.update(pick)
                    orders[arm][q,b]=pick
                    ranks[arm].append([q,b,keys[:10]])
    sizes=dict.fromkeys(ARMS,small)
    sizes.update(set=sets,image_cache=images)
    return {k:(orders[k],sizes[k]) for k in ARMS},dict(costs),dict(timings),dict(ranks)

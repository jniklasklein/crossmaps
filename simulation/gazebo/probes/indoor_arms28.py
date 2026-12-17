"""Blind paired indoor replay. A–E are E27; R removes only E's ID history.

The caller supplies immutable observations, ordered by receipt. There is no
reference loader, pair grid, or preselected set of overlaps in this process.
"""
from collections import defaultdict
from dataclasses import replace
from functools import lru_cache
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import time

import cv2

from collab_object_retrieval import ObjectIndex
import collab_scene_pipeline as pipe
import scene_replay27 as base


# SHA256 of the sorted E27 sources() manifest, fixed before either dataset.
E27 = '64ac110ddf4d30601f34a2327784ef69c8d1674384d3c4173c401bceed376b64'
ARMS = {**pipe.ARMS, 'R': pipe.ARMS['E']}


def sources():
    code = base.sources()
    if sha256(json.dumps(code, sort_keys=True).encode()).hexdigest() != E27:
        raise ValueError('Frozen E27 sources changed')
    return {**code, Path(__file__).name: base.digest(Path(__file__))}


class _FrameIndex(ObjectIndex):
    """Keep the original CMO1 packet. Scope decoded owners to one capture.

    Neither dropping IDs nor setting mode='segments' is the right control:
    several parts of one object must still compete for just one vote. The
    highest-quality patch for each owner is still its within-frame prototype.
    """
    def add_encoded(self, payload):
        fid = super().add_encoded(payload)
        space, patches, _ = self._frames[fid]
        self.remove(fid)
        rows = [replace(p, track=(fid, p.track)) for p in patches]
        self._frames[fid] = space, rows, payload
        for p in reversed(rows):
            self._tracks[space, p.track][fid] = p
        return fid


def _reset_rankings(frames):
    # Match pipe.rankings' tie batches, changing only the receiver's index.
    directory = pipe.Directory('graph')
    directory.indices = defaultdict(_FrameIndex)
    orders, sizes = {}, {}
    for _, batch in groupby(frames, key=lambda x: x['arrival_s']):
        now = list(batch)
        for f in now:
            packet = pipe.encode(f, 'graph')
            key = directory.ingest(f['robot_id'], f['source_id'], packet)
            sizes[key] = len(packet)
        for f in now:
            owner, key = f['robot_id'], f['id']
            for peer in sorted(directory.indices):
                if peer != owner:
                    orders[key, peer] = directory.nominate(owner, key, peer)
    return orders, sizes


def schedule(frames):
    if not frames:
        raise ValueError('No indoor keyframes')
    plans = base.schedule(frames)
    orders, sizes = _reset_rankings(frames)
    graph, announced = plans['graph']
    if list(orders) != list(graph) or sizes != announced:
        raise ValueError('ID control changed releases or packet size')
    for q in (1, 2, 3):
        end = frames[len(frames)*q//4]['arrival_s']
        earlier, sent = _reset_rankings([f for f in frames if f['arrival_s'] <= end])
        if (earlier != {k: v for k, v in orders.items() if k[0] in sent}
                or sent != {k: sizes[k] for k in sent}):
            raise ValueError('Suffix-dependent ID control')
    plans['reset'] = orders, sizes
    return plans


def _batches(pairs):
    """Limit unpacked RGB-D targets and native feature cache working set."""
    keys, targets, batch = set(), set(), []
    for q, t in sorted(pairs, key=lambda p: (p[1], p[0])):
        if len(keys | {q, t}) > 192 or len(targets | {t}) > 64:
            yield batch, keys
            keys, targets, batch = set(), set(), []
        keys.update((q, t))
        targets.add(t)
        batch.append((q, t))
    if batch:
        yield batch, keys


class _Packets:
    """A bounded decode cache; each subscriber still pays its own bill."""
    def __init__(self):
        packets = self.packets = {}
        self._mono = lru_cache(maxsize=64)(lambda key: pipe.unpack(packets[key][0]))

    def __getitem__(self, key):
        pair = self.packets[key]
        return tuple(map(len, pair)), self._mono(key), pair


def measure(frames, plans, workers):
    # Only evaluate the union of actual requests, once per directed pair.
    # Batching affects pure function evaluation, never request or proof order.
    pairs = {(q, t) for orders, _ in plans.values()
             for (q, _), keys in orders.items() for t in keys}
    data = {f['id']: f for f in frames}
    checks, inventory = {}, _Packets()
    start = time.monotonic()
    for batch, keys in _batches(pairs):
        orders = defaultdict(list)
        for q, t in batch:
            orders[q, data[t]['robot_id']].append(t)
        fitted, cache, _ = base.measure([data[k] for k in sorted(keys)],
                                        {'union': (orders, {})}, {}, workers)
        checks.update(fitted)
        for key in cache:
            inventory.packets[key] = cache[key][2]
        del cache
        print('indoor geometry', len(checks), '/', len(pairs),
              round(time.monotonic() - start, 1), 's', flush=True)
    if checks.keys() != pairs:
        raise ValueError('Native geometry coverage mismatch')
    return checks, inventory, dict(pairs=len(pairs), evaluated=len(checks), uncached=len(pairs))


def run(name, frames, receipt, out, workers=4):
    """Seal predictions in a fresh directory, without consulting labels."""
    out = Path(out)
    code = sources()
    out.mkdir(exist_ok=False)
    cv2.setNumThreads(1)
    info = base.describe(frames)
    print(name, info, flush=True)
    plans = schedule(frames)
    checks, inventory, audit = measure(frames, plans, workers)
    hashes = {}
    for arm, policy in ARMS.items():
        plan = plans['reset' if arm == 'R' else policy.rank]
        result = base.replay(frames, policy, plan, inventory, checks)
        if arm == 'C':
            graph_queries = result['queries']
        elif arm == 'D':
            if result['queries'] != graph_queries:
                raise ValueError('Context changed search')
            eager = result
        elif arm == 'E':
            if any(v != result[k] for k, v in eager.items() if k not in ('wire', 'bytes')):
                raise ValueError('Staging changed predictions')
            del eager
        path = out / (arm+'.json')
        base.dump(path, result)
        hashes[arm] = base.digest(path)
        print(arm, len(result['fits']), len(result['rows']), len(result['proofs']),
              result['bytes'], flush=True)
        del result
    if code != sources():
        raise ValueError('Indoor prediction sources changed during replay')
    seal = dict(name=name, inputs=receipt, observations=info, audit=audit, hashes=hashes,
                code=code, adapter=receipt.get('adapter'))
    base.dump(out/'seal.json', seal)
    return seal


def read_predictions(out):
    out = Path(out)
    seal = json.loads((out/'seal.json').read_bytes())
    if seal['code'] != sources() or set(seal['hashes']) != set(ARMS):
        raise ValueError('Different code or incomplete trial')
    preds = {}
    for k, h in seal['hashes'].items():
        raw = (out / (k+'.json')).read_bytes()
        if sha256(raw).hexdigest() != h:
            raise ValueError('Modified predictions')
        preds[k] = json.loads(raw)
    return seal, preds

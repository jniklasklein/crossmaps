"""Online peer protocol: one image anchor, one optional multi-view challenge.

Receivers know only delivered updates, their own frames and purchased replies.
One reliable copy per publisher can be shared read-only by equal-prefix peers.
Counters and evidence caches are private to the directed peer relationship.
"""
from collections import Counter
import struct
import numpy as np

from collab_scene_pipeline import Lane, _nbytes
from collab_retrieval_exchange import _GlobalIndex
from collab_memory29 import Memory
from collab_hypotheses29 import hypotheses, rank

CREDIT = 128 * 1024
ARMS = ('A', 'H', 'Q', 'AL', 'HL', 'QL')


class Wallet(Lane):
    """Credit released with each announcement, never borrowed from later views."""
    def __init__(self, capped):
        super().__init__()
        self.capped = capped
        self.credit = 0
        self.stats = Counter()

    def advertise(self, key, size):
        self.credit += CREDIT
        self.charge_summary(key, size)
        if self.capped and self.remaining < 0:
            raise ValueError('Update cannot be delivered inside one release budget')

    @property
    def remaining(self):
        return self.credit - sum(self.payload.values())

    def buy(self, key, sizes):
        # Reserve enough for both stages before sending the request. Release
        # unused chroma credit immediately on geometric failure. A cache hit
        # does not transfer a reply or pay a second header.
        price = sum(_nbytes('get', key, [k]) + _nbytes(k, key) + size
                    for k, size in zip(('geometry','context'), sizes, strict=True)
                    if (key, k) not in self.seen)
        if self.capped and price > self.remaining:
            self.stats['over_budget'] += 1
            return False
        if not self.fetch(key, ['geometry'], sizes):
            self.stats['cache_hits'] += 1
        return True

    def context(self, key, sizes):
        if (key, 'geometry') not in self.seen:
            raise ValueError('Cannot order context without geometry')
        self.fetch(key, ['context'], sizes)
        if self.capped and self.remaining < 0:
            raise AssertionError('Overspent')


class Archive:
    """Local memory and an independently decoded mirror of each announcement."""
    def __init__(self, frame):
        identity = (frame['robot_id'], frame['source_id'])
        self.local = Memory(*identity)
        self.peer = Memory(*identity)
        self.images = _GlobalIndex()
        self.sizes = {}

    def add(self, frame, lengths):
        key = frame['id']
        if (frame['robot_id'], frame['source_id']) != (self.local.owner, self.local.session):
            raise ValueError('Peer changed sessions')
        if key in self.sizes:
            raise ValueError('Duplicate camera ID')
        # All policies pay for the exact length quote. Global-only peers
        # receive no object state. Hybrid peers pay for the same global
        # descriptor inside the object packet, not for a second copy.
        quote = struct.pack('<II', *lengths)
        basic = _GlobalIndex()
        basic.add(frame)
        image = basic.encode(key)
        delta = self.local.publish(dict(frame, geometry_bytes=lengths[0]))
        self.peer.ingest(delta)
        if self.images.add_encoded(image) != key or key not in self.peer.views:
            raise ValueError('Unbound announcement')
        self.sizes[key] = struct.unpack('<II', quote)
        return len(image) + len(quote), len(delta) + 4


def shortlist(own, other, key):
    """Compute hypotheses before any image requests. No global coordinates."""
    images = [fid for fid, _ in own.images.rank(key, other.images, 'global')[:2]]
    poses = hypotheses(own.local, other.peer, key)
    return images, poses


def choose(arm, wallet, own, peer, key, images, poses, first_pose):
    """One challenge per query. Never buy a third opportunity on failure."""
    backup = images[1:2]
    if arm[0] == 'A' or not poses:
        return backup
    active = arm[0] == 'Q'
    wallet.stats['placed'] += 1
    wallet.stats['multiple'] += int(len(poses) > 1)
    if active and first_pose is not None:
        wallet.stats['conditioned'] += 1
    cached = {fid for fid, kind in wallet.seen if kind == 'geometry'}
    ranked = rank(own, peer, key, poses, active=active, cached=cached,
                  exclude=set(images[:1]), first_pose=first_pose if active else None)
    if not ranked:
        return backup
    if ranked[0] in images[:1] or ranked[0] not in peer.views:
        raise ValueError('Challenge is not an available different observation')
    wallet.stats['graph_choices'] += 1
    wallet.stats['changed'] += int(ranked[:1] != backup)
    return ranked[:1]


def request(arm, wallet, query, own, other, images, poses, verify):
    """Execute against an isolated packet service (real or replay).

    verify(q, t, wallet) is invoked only after buying geometry. It must
    charge context through wallet.context if and only if geometry passes.
    The second request can use that first fit, never an optimized pose.
    """
    key = query['id']
    targets, fits, first_pose = [], [], None
    for slot in range(2):
        pick = (images[:1] if not slot else
                choose(arm, wallet, own.local, other.peer, key, images, poses, first_pose))
        if not pick:
            continue
        target, = pick
        if not wallet.buy(target, other.sizes[target]):
            continue
        if slot and pick != images[1:2]:
            wallet.stats['changed_paid'] += 1
        targets.append(target)
        row = verify(key, target, wallet)
        if row is not None:
            if (target, 'context') not in wallet.seen:
                raise ValueError('Missing paid context')
            fits.append(row)
            if not slot and not row['context']['veto'] and arm[0] == 'Q':
                first_pose = (other.peer.views[target].pose @ np.asarray(row['T']) @
                              np.linalg.inv(own.local.views[key].pose))
    return targets, fits

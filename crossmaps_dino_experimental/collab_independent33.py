"""E33: find surface pairs without track IDs, then let parents budget votes.

This is an experimental cache ranking signal. It neither creates shared IDs
nor changes the registration test. Only the local query has expanded parts.
"""
from dataclasses import dataclass, replace

import numpy as np

import collab_cached_layout30 as layout
import collab_correspondence31 as prior
from collab_scene_context import _sample


@dataclass(frozen=True)
class Parts(prior.Local):
    # weight is intrinsic sample quality. This *separate* tracking factor
    # applies only after association, even for an untracked singleton.
    reliability: np.ndarray


def describe(view):
    """Describe a paid compact packet (or an already prepared local view)."""
    patches = view['surfaces']
    # Preserve the frozen landmark extractor's measurements exactly, with
    # one neutral handle per part so it cannot discount missing tracks.
    capture = layout.describe(dict(view, surfaces=[
        dict(p, entity_id=k) for k, p in enumerate(patches)]))
    if capture.objects is None:
        return capture
    xyz = np.concatenate([p['points_camera'] for p in patches])
    valid, near, far, _ = _sample(view, xyz)
    valid &= np.maximum(abs(near-xyz[:, 2]), abs(far-xyz[:, 2])) < .05
    offsets = np.cumsum([0]+[len(p['points_camera']) for p in patches[:-1]])
    counts = np.add.reduceat(valid, offsets)
    kept = tuple(p for p, n in zip(patches, counts) if n >= 8)
    if len(kept) != len(capture.objects.weight):
        raise ValueError('Mismatched surface provenance')
    keys, owners, reliability = {}, [], []
    for k, p in enumerate(kept):
        owner = p.get('entity_id')
        missing = owner is None or str(owner).startswith('part:')
        key = ('missing', k) if missing else ('tracked', owner)
        owners.append(keys.setdefault(key, len(keys)))
        reliability.append(.72 if missing else 1.)
    capture.objects = Parts(**vars(replace(capture.objects, owners=np.array(owners))),
                            parts=kept, scale=np.array([p.get('scale', 1.) for p in kept]),
                            reliability=np.array(reliability))
    return capture


def query(frame):
    return describe(prior.prepare(frame))


def _independent(parts):
    # The frozen selector uses the owner column as its one-to-one key.
    # A row index makes this a part constraint, not a parent constraint.
    return None if parts is None else replace(parts, owners=np.arange(len(parts.points)))


def correspond(a, b, T):
    """Compact-first; mutual fallback. No owner information until voting."""
    found = prior.correspond(_independent(a), _independent(b), T)
    if not found.pairs:
        return found
    i, j = np.array([(p.i, p.j) for p in found.pairs]).T
    u, v = a.owners[i], b.owners[j]
    strength = np.array([p.affinity for p in found.pairs]) * a.scale[i]
    strength *= np.sqrt(a.reliability[i] * b.reliability[j])
    left, shared_a = prior._budget(u, strength)
    right, shared_b = prior._budget(v, strength)
    votes = strength * np.minimum(left, right)
    pairs = tuple(replace(p, vote=float(w), shared=bool(shared))
                  for p, w, shared in zip(found.pairs, votes, shared_a | shared_b))
    agreement = found.agreement
    agreement[(u[:, None] == u) | (v[:, None] == v)] = 0.
    evidence = .45 * votes.max() + np.sqrt(votes @ agreement @ votes)
    return prior.Report(pairs, agreement, float(1 - np.exp(-evidence / 2.5)))


def rerank(query, choices, placement):
    if placement is None or len(choices) < 2:
        return choices[0][0]
    predicted = placement @ query.pose

    def score(row):
        _, cosine, target = row
        T = np.linalg.inv(target.pose) @ predicted
        overlap = .5 * (layout._coverage(query, target, T)
                        + layout._coverage(target, query, np.linalg.inv(T)))
        base = cosine + .22 * overlap + .05 * max(0., T[2, 2])
        return base + .22 * correspond(query.objects, target.objects, T).score

    return max(choices, key=score)[0]

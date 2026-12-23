"""Reconstruct E30 G/S nominations from the sealed, release-ordered purchases.

The logs record paid targets, not the shortlist or the pose at search time.
Replay the image directory and each directed receiver's cache/placement
history, using recorded fit outcomes only *after* their slot. S consumes G's
requests; its later deferrals must not influence the search. No optimized
poses, map, reference, new visual inference or repeated verifier are needed.
"""
from collections import defaultdict
from functools import lru_cache
from itertools import groupby
import json

import numpy as np

import collab_cached_layout30 as layout
from collab_retrieval_exchange import _GlobalIndex
from collab_scene_context import _nodes
from inspect_landmark_views import _bound


def _announce(frame):
    with _bound(*frame.features) as data:
        meta = json.loads(data['metadata'].item())
        return dict(id=frame['id'], feature_space_id=meta['feature_space_id'],
                    global_descriptor=data.get('global_descriptor'))


def _raw(frame):
    """Local query only; a peer must go through the compact packet filter."""
    with _bound(*frame.features) as data:
        meta = json.loads(data['metadata'].item())
        surfaces = meta['surfaces']
        for i, patch in enumerate(surfaces):
            patch['points_camera'] = data.get(f's{i}_points_camera')
    return dict(id=frame['id'], robot_id=frame['robot'], K=frame['K'],
                T_local_camera=frame['local'], depth=frame['depth'], surfaces=surfaces,
                rgb=np.ascontiguousarray(frame['rgb'][..., ::-1]))


def _view(frame):
    # Equivalent to unpack(*pack(frame)) without recompressing native images.
    # Preserve the original part index/ID for highlighting, not for matching.
    raw = _raw(frame)
    surfaces = []
    for i, patch in enumerate(raw['surfaces']):
        for node in _nodes(dict(surfaces=[patch])):
            owner = f'part:{i}' if patch.get('entity_id') is None else node.owner
            surfaces.append(dict(points_camera=node.points, quality=1.,
                                 entity_id=owner, local_id=str(patch['local_id'])))
    return dict(raw, surfaces=surfaces)


class _Lane:
    def __init__(self):
        self.geometry = set()
        self.context = set()
        self.history = layout.Placement()

    def explain(self, ranked, t, pose):
        anchor = ranked[0][0]
        cosine = dict(ranked)[t]
        info = dict(anchor=anchor, cosine=cosine, choices=[], placement=None,
                    votes=len(self.history.votes), changed=False)
        if t == anchor:
            return dict(info, slot=1, baseline=anchor, reason='first_choice')
        # memory_cache29.select: the highest-ranked other *geometry* hit,
        # or the ordinary runner-up. Full context is a stricter requirement.
        runner = next((k for k, _ in ranked[1:] if k in self.geometry), ranked[1][0])
        info.update(slot=2, baseline=runner, changed=t != runner)
        if runner not in self.context:
            return dict(info, reason='context_missing')
        choices = [(k, s) for k, s in ranked[1:] if k in self.context][:12]
        if len(choices) < 2:
            return dict(info, reason='too_few_cached')
        placement = self.history.predict(pose)
        if placement is None:
            return dict(info, reason='competing_priors' if info['votes'] else 'no_prior')
        if t not in dict(choices):
            raise ValueError('Recorded target is not in the paid shortlist')
        return dict(info, reason='ranked', choices=choices, placement=placement)

    def record(self, q, t, frames, fit):
        self.geometry.add(t)
        if fit is not None:
            # Even a vetoed fit bought the packet. Only non-vetoed fits vote.
            self.context.add(t)
            self.history.add(q, t, frames[q]['local'], frames[t]['local'], fit)


class Proposals:
    """One bounded, lazy RGB-D feature cache and one trace per paid G/S pair."""

    def __init__(self, frames, pred):
        by_key = {f['id']: f for f in frames}
        self.view = lru_cache(8)(lambda key: _view(by_key[key]))
        view = self.view
        self.features = lru_cache(24)(lambda key: layout.describe(view(key)))
        self._traces = {}
        g = pred['G']
        if g['queries'] != pred['S']['queries']:
            raise ValueError('G and S did not share purchases')
        fits = {(f['q'], f['t']): f for f in g['fits']}
        purchases = iter(zip(g['queries'], pred['CL']['queries'], strict=True))
        lanes, indices = defaultdict(_Lane), defaultdict(_GlobalIndex)
        for _, group in groupby(frames, key=lambda f: f['time']):
            # All simultaneous announcements enter the directory before checks.
            batch = list(group)
            for frame in batch:
                indices[frame['robot']].add(_announce(frame))
            for frame in batch:
                x, q = frame['robot'], frame['id']
                for y in sorted(indices.keys() - {x}):
                    pair = next(purchases, None)
                    if pair is None or any(row[:2] != [q, y] for row in pair):
                        raise ValueError('Recording release order differs from E30')
                    selected, control = (row[2] for row in pair)
                    if not selected and not control:
                        continue
                    ranked = indices[x].rank(q, indices[y], 'global')
                    lane = lanes[x, y]
                    # The image anchor can be over budget while slot 2 is a
                    # cache hit. Do not equate paid order with proposal slot.
                    for t, original in zip(selected, control, strict=True):
                        info = lane.explain(ranked, t, frame['local'])
                        if (original != info['baseline'] or
                                info['changed'] and info['reason'] != 'ranked'):
                            raise ValueError('Inconsistent cache control or substitution')
                        self._traces[q, t] = info
                        lane.record(q, t, by_key, fits.pop((q, t), None))
        if next(purchases, None) is not None or fits:
            raise ValueError('Unmatched E30 queries or fits')
        rows = self._traces.values()
        counts = dict(eligible=sum(r['reason'] in ('ranked', 'no_prior', 'competing_priors')
                                   for r in rows),
                      placed=sum(r['reason'] == 'ranked' for r in rows),
                      swaps=sum(r['changed'] for r in rows))
        if any(g['stats'].get(k, 0) != n for k, n in counts.items()):
            raise ValueError('Replay does not reproduce recorded nomination counts')

    def trace(self, q, t):
        """Return pre-fit state; placement maps query-local to peer-local."""
        return self._traces[q, t]

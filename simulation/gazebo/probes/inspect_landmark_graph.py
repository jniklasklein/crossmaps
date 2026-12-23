"""Explain a recorded E30–34 choice without changing the sealed experiment.

A predicted camera placement explains retrieval. The measured fit and the
final team map are alternative displays of those same part correspondences.
When no layout vote took place, a fit can only explain a hypothetical graph.
"""
import weakref
from functools import lru_cache, partial
from itertools import combinations
from types import SimpleNamespace

import numpy as np

import collab_cached_layout30 as layout
import collab_correspondence31 as corr
import collab_independent33 as independent
from inspect_graph_votes import extract, _surfaces, _side
from inspect_proposals import Proposals, _raw, _view


def compact_parents(frame, tree, stage):
    """Apply the sealed owner field to exactly the paid peer rows.

    The E30 packet encoder emits entity:<id> or part:<original ordinal>.
    Do not give the scorer remote masks or DINO features via the inspector.
    """
    peer = _view(frame)
    labels = tree['owners'][stage]
    for row in peer['surfaces']:
        owner = labels[row['local_id']]
        if owner is not None:
            row['entity_id'] = 'entity:'+str(owner)
    return peer


def expanded_graph(frame, peer, query, target, T, scorer=corr):
    a, b = query.objects, target.objects
    r = scorer.correspond(a,b,T)
    # A same-camera counterfactual, not a lookup by check number: another
    # arm could have bought a different view or estimated a different pose.
    comparison = {}
    if scorer is independent:
        old = corr.correspond(corr.query(frame).objects, layout.describe(peer).objects, T)
        comparison['prior_pairs'] = [[str(a.parts[p.i]['local_id']), str(b.parts[p.j]['local_id'])]
                                     for p in old.pairs]
    if not r.pairs:
        return dict(score=r.score,pairs=[],edges=[],**comparison)
    local = corr.prepare(frame)
    left, right = _surfaces(local, a), _surfaces(peer, b)
    pairs = [dict(affinity=p.affinity, coverage=p.coverage, appearance=p.appearance,
                  legacy=p.legacy, expanded=p.expanded, shared=p.shared, vote=p.vote,
                  sides=[_side(local,left,a,p.i),_side(peer,right,b,p.j)]) for p in r.pairs]
    edges = []
    for (i,p),(j,q) in combinations(enumerate(r.pairs),2):
        support = float(r.agreement[i,j])
        if support > 0:
            edges.append(dict(a=i, b=j, da=float(a.distances[p.i,q.i]),
                              db=float(b.distances[p.j,q.j]), agreement=support,
                              weight=2*p.vote*q.vote*support))
    edges.sort(key=lambda e:-e['weight'])
    return dict(pairs=pairs, edges=edges, score=r.score, **comparison)


def assignment_scorer(method):
    # Keep SciPy optional on E30–33-only dashboards.
    import collab_assignment34 as assignment
    if method == 'N':
        return independent
    return SimpleNamespace(
        query=assignment.query,
        correspond=partial(assignment.correspond, method=method),
        rerank=partial(assignment.rerank, method=method))


def assignment_graph(frame, peer, query, target, T, active):
    """Same cameras, hierarchy and transform, irrespective of replay winners."""
    import collab_assignment34 as assignment
    graphs = {k: expanded_graph(frame, peer, query, target, T, assignment_scorer(k))
              for k in assignment.METHODS}
    original = [[side['part'] for side in p['sides']] for p in graphs['N']['pairs']]
    for k in ('HG', 'GC'):
        graphs[k]['prior_pairs'] = original
    return dict(graphs[active], assignments=graphs)


def ranking(query, choices, placement, selected, expanded=False, scorer=corr):
    """Same shortlist and pose history, with and without the object term."""
    predicted = placement @ query.pose
    scores = []
    for key, cosine, candidate in choices:
        T = np.linalg.inv(candidate.pose) @ predicted
        facing = max(0., T[2, 2])
        overlap = .5 * (layout._coverage(query, candidate, T)
                        + layout._coverage(candidate, query, np.linalg.inv(T)))
        support = (scorer.correspond(query.objects, candidate.objects, T).score if expanded else
                   layout.consistency(query.objects, candidate.objects, T))
        base = cosine + .22 * overlap + .05 * facing
        scores.append(dict(id=key, image=float(cosine), base=float(base), support=support,
                           total=float(base + .22 * support)))
    scores.sort(key=lambda row: -row['total'])
    winner = (scorer.rerank(query, choices, placement) if expanded else
              layout.rerank(query, choices, placement, objects=True))
    if scores[0]['id'] != selected or winner != selected:
        raise ValueError('Replay did not reproduce the saved choice')
    control = layout.rerank(query, choices, placement, objects=False)
    return dict(scores=scores, control=control)


class GraphReplay:
    def __init__(self, scene, expanded=False, stage=None):
        self.scene = weakref.proxy(scene)
        self.expanded = expanded
        # J/K use the G/S scheduling protocol but have their own directed
        # histories. Never explain a changed choice using the parent's fits.
        decisions = (dict(scene.pred,G=scene.pred['J'],S=scene.pred['K'])
                     if expanded else scene.pred)
        # E33 policies own their histories but reuse E32's local trees.
        self.assignment = stage if stage in ('N','HG','GC') and 'GC' in scene.pred else None
        self.stage = {'I':'J', 'N':'O', 'HG':'O', 'GC':'O'}.get(stage, stage)
        self.scorer = independent if stage in ('I', 'N') else corr
        if self.assignment:
            self.scorer = assignment_scorer(stage)
        primary = 'J' if expanded else 'G'
        if stage:
            primary = stage
            decisions = dict(G=scene.pred[stage], S=scene.pred[scene.deferred[stage]],
                             CL=dict(queries=scene.baselines[stage]))
        self.proposals = Proposals(scene.frames, decisions)
        if stage:
            # Proposals derives the shortlist from image embeddings only.
            # Reconstruct the changed packet owners before scoring that list.
            src = self.scene
            partition = self.stage
            describe = layout.describe if self.scorer is corr else independent.describe
            view = lru_cache(8)(lambda k: compact_parents(
                src.frames[src.ids[k]], src.trees[k], partition))
            self.proposals.view = view
            self.proposals.features = lru_cache(24)(lambda k: describe(view(k)))
        self.ranked = []
        self.swaps = []
        self._links = {}
        for n, event in enumerate(scene.events[primary]):
            row = self.trace(event)
            if row['reason'] == 'ranked':
                self.ranked.append(n)
            if row['changed']:
                self.swaps.append(n)

    def trace(self, event):
        q, t = (self.scene.frames[event[k]]['id'] for k in ('q', 't'))
        return self.proposals.trace(q, t)

    def _query(self, frame):
        raw = _raw(frame)
        if self.stage:
            from collab_consolidation32 import apply
            raw = apply(raw, self.scene.trees[frame['id']], self.stage)
        return raw, self.scorer.query(raw)

    def ranked_links(self, event):
        """Only actual pre-fit assignments. Never a post-fit or preview graph."""
        key = event['q'], event['t']
        if key in self._links:
            return self._links[key]
        trace = self.trace(event)
        if trace['reason'] != 'ranked':
            return ()
        a, b = (self.scene.frames[i] for i in key)
        p, y = self.proposals, b['id']
        T = np.linalg.inv(b['local']) @ (trace['placement'] @ a['local'])
        if self.expanded:
            raw, query = self._query(a)
            graph = expanded_graph(raw, p.view(y), query, p.features(y), T, self.scorer)
        else:
            graph = extract(p.view(a['id']), p.view(y), T)
        links = tuple(tuple(side['part'] for side in row['sides']) for row in graph['pairs'])
        self._links[key] = links
        return links

    def explain(self, arm, n):
        s, p = self.scene, self.proposals
        event = s.events[arm][n]
        q, t = event['q'], event['t']
        a, b = s.frames[q], s.frames[t]
        x, y = a['id'], b['id']
        trace = self.trace(event) if self.stage or arm in ('G', 'S','J','K') else dict(reason='other_method')
        ranked = trace['reason'] == 'ranked'
        result = {k: v for k, v in trace.items() if k not in ('placement', 'choices')}
        result.update(ranked=ranked, swaps=self.swaps, eligible=self.ranked,
                      pairs=[], edges=[], transforms={})
        fit = s.fits[arm].get((q, t))
        transforms = result['transforms']
        if fit:
            transforms['pair'] = [b['local'] @ np.asarray(fit['T']), b['local']]
        if s.summary[arm]['connected']:
            transforms['team'] = [np.asarray(s.pred[arm]['poses'][k]) for k in (x, y)]
        if self.expanded and (ranked or fit):
            raw, query = self._query(a)
        if ranked:
            choices = [(k, cosine, p.features(k)) for k, cosine in trace['choices']]
            result.update(ranking(query if self.expanded else p.features(x), choices,
                                  trace['placement'], y, self.expanded, self.scorer))
            predicted = trace['placement'] @ a['local']
            T = np.linalg.inv(b['local']) @ predicted
            transforms['proposal'] = [predicted, b['local']]
            result['cloud'] = s.pair_cloud(q, t, predicted, b['local'])
        elif fit:
            T = np.asarray(fit['T'])
        if (ranked or fit) and self.assignment:
            result.update(assignment_graph(raw, p.view(y), query, p.features(y), T, self.assignment))
        elif ranked or fit:
            result.update(expanded_graph(raw,p.view(y),query,p.features(y),T,self.scorer) if self.expanded
                          else extract(p.view(x), p.view(y), T))
        if ranked and not np.isclose(result['score'], result['scores'][0]['support'], atol=1e-10, rtol=0):
            raise ValueError('Displayed graph disagrees with nomination')
        result['transforms'] = {k: [m.tolist() for m in matrices] for k, matrices in transforms.items()}
        return result

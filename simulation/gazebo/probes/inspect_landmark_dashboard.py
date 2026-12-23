"""Launch a local replay with the read-only E30–36 match inspector."""
import argparse
from collections import defaultdict
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import sys
import threading

import cv2
import numpy as np

GAZEBO = Path(__file__).resolve().parents[1]
APP = GAZEBO.parents[1] / 'crossmaps_dino_experimental'
REPORTS = GAZEBO / 'baselines/object-guided-landmarks-20261217'
PART_REPORTS = GAZEBO / 'baselines/object-guided-correspondence-20261217'
GROUP_REPORTS = GAZEBO / 'baselines/object-guided-consolidation-20261217'
INDEPENDENT_REPORTS = GAZEBO / 'baselines/object-guided-independent-20261217'
ASSIGNMENT_REPORTS = GAZEBO / 'baselines/object-guided-assignment-20261217'
FUNNEL_REPORTS = GAZEBO / 'baselines/object-guided-funnel-20261217'
IDENTITY_REPORTS = GAZEBO / 'baselines/object-guided-identity-20261218'
JSON = 'application/json; charset=utf-8'
POLICIES = ('CL', 'V', 'P', 'G', 'S', 'U', 'W', 'X')


def read_bound(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError('Replay does not match the saved experiment')
    return json.loads(data)


@lru_cache(maxsize=18)
def funnel(name):
    """Join retrospective E35 aggregates only after loading a sealed E34 scene."""
    data = read_bound(FUNNEL_REPORTS/'funnel.json',
                      'b1af5062d2a697502898652e287c343a712da52a619e85acf459d352089ebc3e')
    check = data['results'][name]
    if 'native_loss' not in check:  # Negative clips have no positive oracle.
        return None
    read_bound(ASSIGNMENT_REPORTS/'scores.json', data['e34'])
    known = check['known_correct']
    native = check['native_path']
    parts = read_bound(FUNNEL_REPORTS/'parts.json',
                       'ab7a058751eddb64c828ceae359a631d23a223d4b7df17db4153516e7f6e5481')
    observations = None
    if name in parts['scenes']:
        row = parts['scenes'][name]
        kind = 'object' if 'object' in row['funnel']['visible'] else 'category'
        counts = row['funnel']['visible'][kind]['counts']
        observations = dict(kind=kind, checks=row['checks'], stages=[
            counts[k] for k in ('visible', 'dominant', 'native', 'compact', 'affinity', 'assigned')])
    return dict(exact=check['pairs']['available'] == check['measured']['available'],
                total=check['queries']['total'], measured=check['measured']['available'],
                possible=check['pairs']['available'], observations=observations,
                queries=[known[k] for k in ('available', 'affordable', 'reachable', 'paid')]
                        + [native['retained'], native['confirmed']])


def use_cases(pred):
    """Distinguish a measurement used later from one confirming a link now."""
    paired = defaultdict(list)
    for event in pred['proofs']:
        i, j = event['earlier'], event['now']
        if not 0 <= i < j < len(pred['rows']):
            raise ValueError('Invalid proof references')
        first, second = [tuple(pred['rows'][k][:2]) for k in (i, j)]
        paired[first].append(('later', second))
        paired[second].append(('now', first))
    return paired


def status(fit, proofs):
    if not fit:
        return 'failed'
    ctx = fit['context']
    if ctx.get('deferred'):
        return 'deferred'
    if ctx['veto']:
        return 'rejected'
    if any(when == 'now' for when, _ in proofs):
        return 'confirmed'
    return 'later' if proofs else 'alone'

def timeline(pred, ids):
    paired = use_cases(pred)
    fits = {(f['q'], f['t']): f for f in pred['fits']}
    links = {}
    events = []
    for q, peer, paid in pred['queries']:
        for slot, t in enumerate(paid):
            key = q, t
            links[key] = len(events)
            fit = fits.get(key)
            events.append(dict(q=ids[q], t=ids[t], peer=peer, order=slot,
                               state=status(fit, paired.get(key, ())),
                               context=fit['context'] if fit else None, other=[]))
    for key, neighbors in paired.items():
        events[links[key]]['other'] = [links[pair] for _, pair in neighbors]
    return events


def xyz(frame, limit):
    """Sample measured RGB-D uniformly over the image, never fill holes."""
    depth = frame['depth']
    step = max(1, int(np.ceil(np.sqrt(depth.size/limit))))
    v, u = np.mgrid[step//2:depth.shape[0]:step, step//2:depth.shape[1]:step].reshape(2, -1)
    z = depth[v, u]
    usable = np.isfinite(z) & (z > .12) & (z <= 12.)
    v, u, z = v[usable], u[usable], z[usable]
    points = np.column_stack((u, v, np.ones(len(z)))) @ np.linalg.inv(frame['K']).T
    return points*z[:, None], frame['rgb'][v, u]


def transformed(T, points):
    return points @ T[:3, :3].T + T[:3, 3]


def pixels(frame, points):
    p = points @ np.asarray(frame['K']).T
    h, w = frame['depth'].shape
    return p[:, :2]/np.maximum(.001, p[:, 2:])/[w, h]


def projected_parts(frame):
    out = []
    for part in frame['parts']:
        points = np.asarray(part['points']).reshape(-1, 3)
        points = points[np.isfinite(points).all(1) & (points[:, 2] > .12) & (points[:, 2] <= 12.)]
        if not len(points):
            continue
        lo, hi = np.percentile(points, [10, 90], axis=0)
        uv = pixels(frame, points)
        valid = np.flatnonzero(((uv >= 0) & (uv < 1)).all(1))
        if len(valid):
            indices = valid[::max(1, (len(valid)+199)//200)]
            out.append(dict(id=str(part['id']), owner=part['owner'],
                            outside=not .07 <= np.linalg.norm(hi-lo) <= 1.25,
                            uv=uv[indices].round(5).tolist(), count=len(valid),
                            points=points[indices].astype(float).round(5).tolist()))
    return out


def rays(a, b, T):
    """Reproject actual witness samples for a fit; no new match decisions."""
    from collab_witness30 import _sample
    points, _, _ = _sample(a, b, T)
    p = points[::max(1, (len(points)+899)//900)]
    return dict(count=len(points),
                uv=np.column_stack((pixels(a, p), pixels(b, transformed(T, p)))).round(5).tolist())


def camera(T, index, label):
    return dict(index=index, position=T[:3, 3].tolist(), forward=T[:3, 2].tolist(),
                label=label, transform=T.tolist())


def cloud_rows(T, sampled, index):
    points, colors = sampled
    return [p+[index]+rgb for p, rgb in zip(transformed(T, points).round(3).tolist(), colors.tolist())]


def label(name):
    if name.startswith('twin_'):
        _, code, kind = name.split('_')
        return 'Gazebo · Twins '+code+' · '+kind
    if name.startswith('2026'):
        return 'Gazebo · Maze '+name[-5:]
    if name.startswith('room'):
        return 'Aria · Room '+name[-1]
    return 'Replica · '+name


def add_references(data, table, a, b, name):
    """Optional offline comparison, joined *after* verifying the nomination.

    The baseline part audit has no row for a newly selected camera pair.
    Never transfer a label by event index, local owner, or display number.
    """
    if not data['ranked']:
        return
    for pair in data['pairs']:
        u, v = pair['sides']
        ref = table.get((a,b,u['part'],v['part']))
        if ref is not None:
            pair['reference'] = dict(geometry=ref['geometry'], label=ref['label'],
                                     kind='instance' if name.startswith('2026') else
                                     'none' if name.startswith('room') else 'semantic')


def annotated_tree(tree, labels):
    """Local reference checks belong to the display, never to graph replay."""
    links = []
    for edge, verdict in zip(tree['links'], labels, strict=True):
        if any(edge[k] != verdict[k] for k in ('a','b','kind')):
            raise ValueError('Different source observations in grouping audit')
        links.append(dict(edge, reference=verdict))
    return dict(tree, links=links)


class Scene:
    deferred = {'D':'T','F':'L','O':'H'}

    def __init__(self, path, report, indoor, drives, extra=None, groups=None, independent=None,
                 assignment=None):
        from inspect_landmark_views import load_scene
        seal = read_bound(path/'seal.json', report['seal'])
        if seal['name'] != path.name or seal['hashes'] != report['predictions']:
            raise ValueError('Mismatched experiment')
        self.frames = load_scene(path.name, indoor, drives, receipt=seal['inputs'])
        self.ids = {frame['id']: i for i, frame in enumerate(self.frames)}
        self.robots = sorted({f['robot'] for f in self.frames})
        self.index = [self.robots.index(f['robot']) for f in self.frames]
        self.pred, self.events, self.fits, self.summary = {}, {}, {}, {}
        self.trees = self.baselines = None
        sources = {k:(path, seal, report) for k in POLICIES}
        if extra:
            dest, newer = extra
            trial = read_bound(dest/'seal.json', newer['seal'])
            if (trial['name'] != path.name or trial['parent'] != report['seal']
                    or trial['inputs'] != seal['inputs'] or trial['hashes'] != newer['predictions']):
                raise ValueError('Different parent experiment or recording')
            sources.update({k:(dest, trial, newer) for k in ('J','K')})
        if groups:
            dest, metrics = groups
            latest = read_bound(dest/'seal.json', metrics['seal'])
            if (not extra or latest['name'] != path.name or latest['parent'] != newer['seal']
                    or latest['inputs'] != seal['inputs'] or latest['hashes'] != metrics['predictions']
                    or any(latest['hashes'][a] != trial['hashes'][a] for a in ('J','K'))):
                raise ValueError('Different consolidation control or recording')
            self.trees = read_bound(dest/'trees.json', latest['trees'])
            self.baselines = read_bound(dest/'baselines.json', latest['baselines'])
            if set(self.trees) != set(self.ids):
                raise ValueError('Wrong local group inventory')
            sources.update({k:(dest, latest, metrics) for k in
                            (*self.deferred, *self.deferred.values())})
        if independent:
            dest, scores = independent
            run = read_bound(dest/'seal.json', scores['seal'])
            if (not groups or run['name'] != path.name or run['parent'] != metrics['seal']
                    or run['inputs'] != seal['inputs'] or run['hashes'] != scores['predictions']
                    or set(run['hashes']) != {'I','Y','N','B'}):
                raise ValueError('Different part-selection control or recording')
            shadow = read_bound(dest/'baselines.json', run['baselines'])
            if shadow != dict(I=self.baselines['J'], N=self.baselines['O']):
                raise ValueError('Part selection changed the recorded purchases')
            self.baselines.update(shadow)
            self.deferred = dict(self.deferred, I='Y', N='B')
            sources.update({k:(dest, run, scores) for k in run['hashes']})
        if assignment:
            dest, comparison = assignment
            test = read_bound(dest/'seal.json', comparison['seal'])
            if (not independent or test['name'] != path.name or test['parent'] != scores['seal']
                    or test['inputs'] != seal['inputs'] or test['hashes'] != comparison['predictions']
                    or set(test['hashes']) != {'HG','HD','GC','GD'}
                    or test['controls'] != {k:run['hashes'][k] for k in ('N','B')}):
                raise ValueError('Different assignment control or recording')
            shadow = read_bound(dest/'baselines.json', test['baselines'])
            if shadow != dict(HG=self.baselines['N'], GC=self.baselines['N']):
                raise ValueError('Assignment changed the recorded purchases')
            self.baselines.update(shadow)
            self.deferred = dict(self.deferred, HG='HD', GC='GD')
            sources.update({k:(dest, test, comparison) for k in test['hashes']})
        for arm,(root, receipt, metrics) in sources.items():
            pred = read_bound(root/(arm+'.json'), receipt['hashes'][arm])
            if set(self.ids) != set(pred['poses']):
                raise ValueError('Unexpected camera inventory')
            self.pred[arm] = pred
            self.events[arm] = timeline(pred, self.ids)
            self.fits[arm] = {(self.ids[f['q']], self.ids[f['t']]): f for f in pred['fits']}
            score = metrics['arms'][arm]
            self.summary[arm] = dict(wire=pred['wire'], bytes=pred['bytes'], proofs=len(pred['proofs']),
                                     connected=len(pred['components']) == 1, checks=len(self.events[arm]),
                                     wrong=score['proofs']['wrong'], unknown=score['proofs']['unknown'],
                                     rmse=(score.get('full') or {}).get('team_m') or
                                     (score.get('trajectory') or {}).get('rmse_m'))
        self.map_points = None
        self.graphs = {}
        self.parts = lru_cache(40)(lambda i: projected_parts(self.frames[i]))
        self.samples = lru_cache(10)(lambda i: xyz(self.frames[i], 22000))

    def index_data(self):
        return dict(robots=self.robots, frames=[dict(id=f['id'], robot=r, time=round(f['time'], 3))
                    for f, r in zip(self.frames, self.index)], arms=self.summary, events=self.events)

    def geometry(self, arm, n):
        event = self.events[arm][n]
        q, t = event['q'], event['t']
        a, b = self.frames[q], self.frames[t]
        data = dict(parts=[self.parts(q), self.parts(t)])
        if self.trees and arm in ('J','K',*self.deferred,*self.deferred.values()):
            data['trees'] = [self.trees[f['id']] for f in (a,b)]
        fit = self.fits[arm].get((q, t))
        if not fit:
            return data
        T = np.asarray(fit['T'])
        # Use the measured fit, even on rejected pairs. Orient with the
        # target's local gravity axis; never pretend this is a shared map.
        A, B = b['local'] @ T, b['local']
        data.update(rays=rays(a, b, T), distance=float(np.linalg.norm(T[:3, 3])),
                    angle=float(np.degrees(np.arccos(np.clip(T[2, 2], -1, 1)))),
                    cloud=self.pair_cloud(q, t, A, B))
        return data

    def pair_cloud(self, q, t, A, B):
        rows = [(A, q), (B, t)]
        return dict(points=sum((cloud_rows(P, self.samples(i), self.index[i]) for P, i in rows), []),
                    cameras=[camera(P, self.index[i], self.robots[self.index[i]]) for P, i in rows],
                    paths=[], edges=[])

    def graph_replay(self, arm):
        from inspect_landmark_graph import GraphReplay
        stage = next((k for k,v in self.deferred.items() if arm in (k,v)), None)
        expanded = bool(stage) or arm in ('J','K')
        key = stage or expanded
        if key not in self.graphs:
            self.graphs[key] = GraphReplay(self, expanded, stage)
        return self.graphs[key]

    def graph_data(self, arm, n):
        return self.graph_replay(arm).explain(arm, n)

    def team(self, arm):
        pred = self.pred[arm]
        if len(pred['components']) != 1:
            raise ValueError('Disconnected maps have no joint frame')
        if self.map_points is None:
            self.map_points = [xyz(f, 67000//len(self.frames)) for f in self.frames]
        points, poses = [], []
        trails = [[] for _ in self.robots]
        for frame, sampled, i in zip(self.frames, self.map_points, self.index):
            T = np.asarray(pred['poses'][frame['id']])
            points.extend(cloud_rows(T, sampled, i))
            poses.append(camera(T, i, self.robots[i]))
            trails[i].append(poses[-1]['position'])
        return dict(points=points, poses=poses,
                    paths=[dict(index=i, points=t) for i,t in enumerate(trails)])

    @staticmethod
    def jpeg(frame):
        ok, image = cv2.imencode('.jpg', frame['rgb'][..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 93])
        if not ok:
            raise ValueError('Cannot decode frame')
        return image.tobytes()


class Inspector:
    """Fixed inventory, no client-provided filesystem paths or write endpoints."""
    def __init__(self, indoor, runs, mazes, drives=GAZEBO/'.runtime', *, parts=None, groups=None,
                 independent=None, assignment=None, identities=None):
        self.indoor, self.drives = indoor, drives
        self.lock = threading.Lock()
        self.inventory = {}
        self.trials = {}
        self.groups = {}
        self.independent = {}
        self.assignment = {}
        self.identities = identities
        if identities:
            if not assignment:
                raise ValueError('E36 requires its E34 camera decisions')
            expected = json.loads((IDENTITY_REPORTS/'scores.json').read_bytes())['seal']
            self.identity_hashes = read_bound(identities/'seal.json',expected)['recordings']
        self.group_labels = {}
        if groups:
            if not parts:
                raise ValueError('E32 requires the sealed E31 controls')
            results = json.loads((GROUP_REPORTS/'scores.json').read_bytes())['results']
            self.groups = {k:(groups/k,r) for k,r in results.items() if (groups/k/'seal.json').is_file()}
            if (groups/'labels32.json').is_file():
                digest = (GROUP_REPORTS/'labels.sha256').read_text().strip()
                audit = json.loads((GROUP_REPORTS/'audit.json').read_bytes())
                labels = read_bound(groups/'labels32.json',digest)
                if labels['seal'] != audit['seal']:
                    raise ValueError('Local labels do not match the grouping audit')
                self.group_labels = labels['recordings']
        self.references = {}
        if parts:
            results = json.loads((PART_REPORTS/'scores.json').read_bytes())['results']
            self.trials = {k:(parts/k,r) for k,r in results.items() if (parts/k/'seal.json').is_file()}
            if (parts/'labels.json').is_file():
                audit = json.loads((PART_REPORTS/'parts.json').read_bytes())
                evidence = read_bound(parts/'labels.json', (PART_REPORTS/'labels.sha256').read_text().strip())
                if evidence['seal'] != audit['seal']:
                    raise ValueError('Reference audit uses different correspondences')
                for name, checks in evidence['recordings'].items():
                    self.references[name] = {(c['q'],c['t'],row['a'],row['b']):row
                                             for c in checks for row in c['rows']}
        if independent and not groups:
            raise ValueError('E33 requires the sealed E32 groups')
        if assignment and not independent:
            raise ValueError('E34 requires the sealed E33 control')
        for root, reports, labels, inventory in (
                (independent, INDEPENDENT_REPORTS, 'labels33.json', self.independent),
                (assignment, ASSIGNMENT_REPORTS, 'labels34.json', self.assignment)):
            if not root:
                continue
            results = json.loads((reports/'scores.json').read_bytes())['results']
            inventory.update({k:(root/k,r) for k,r in results.items() if (root/k/'seal.json').is_file()})
            if (root/labels).is_file():
                audit = json.loads((reports/'audit.json').read_bytes())
                evidence = read_bound(root/labels, audit['labels'])
                if evidence['seal'] != audit['seal']:
                    raise ValueError('Different part assignment audit')
                for name, checks in evidence['recordings'].items():
                    table = self.references.setdefault(name, {})
                    for c in checks:
                        for row in c['rows']:
                            k = c['q'], c['t'], row['a'], row['b']
                            if k in table and any(table[k][f] != row[f] for f in ('geometry','label')):
                                raise ValueError('Contradictory part references for one camera pair')
                            table[k] = row
        for folder, report in [(runs, 'scores.json'), (mazes, 'maze.json')]:
            if folder:
                results = json.loads((REPORTS/report).read_bytes())['results']
                for name, result in results.items():
                    if (folder/name/'seal.json').is_file():
                        self.inventory[name] = (folder/name, result)
        if not self.inventory:
            raise ValueError('No sealed E30 predictions in the provided directories')
        self.scene = lru_cache(1)(self._load)
        self.search = None

    def query(self, payload):
        from inspect_clip_search import RecordedSearch, request_fields
        from collab_dashboard import QueryUnavailable
        name, text = request_fields(payload, self.inventory)
        try:
            with self.lock:
                frames = self.scene(name).frames
                if self.search is None:
                    self.search = RecordedSearch()
            # Loading weights and encoding the prompt need no replay-state lock.
            return self.search.search(name, frames, text)
        except (ValueError, KeyError, OSError, IndexError) as exc:
            raise QueryUnavailable('Recorded camera evidence is missing or inconsistent.') from exc

    def _load(self, name):
        path, report = self.inventory[name]
        scene = Scene(path, report, self.indoor, self.drives, self.trials.get(name),
                      self.groups.get(name), self.independent.get(name), self.assignment.get(name))
        if self.identities and name in self.assignment:
            root = self.identities/name
            seal = read_bound(root/'seal.json',self.identity_hashes[name])
            if seal['name'] != name or seal['parent'] != self.assignment[name][1]['seal']:
                raise ValueError('Different parent replay for shared identities')
            scene.identities,scene.memory = {},{}
            for arm,digest in seal['hashes'].items():
                roster = read_bound(root/(arm+'.json'),digest)
                scene.identities[arm] = roster['entities']
                scene.memory[arm] = roster['memory']
                scene.summary[arm].update(sharedCount=len(roster['entities']),memoryCount=len(roster['memory']))
        return scene

    def __call__(self, path):
        # Only the read-only, loopback inspector serves these display assets.
        assets = {
            '/api/inspect/trajectories.js': 'text/javascript; charset=utf-8',
            '/api/inspect/trajectories.css': 'text/css; charset=utf-8',
            '/api/inspect/trajectories.json': JSON,
        }
        if path in assets:
            asset = GAZEBO.parents[1] / 'docs/object-guided-alignment' / Path(path).name
            return asset.read_bytes(), assets[path]
        if path == '/api/inspect/list':
            return {k:label(k) for k in sorted(self.inventory, key=label)}, JSON
        entity = re.fullmatch(r'/api/inspect/([\w-]+)/(entity|memory)/([A-Z]+)/([0-9]{1,5})/([\w.%:-]{1,384})', path)
        if entity:
            from urllib.parse import unquote
            from inspect_entity import entity_trace
            name, mode, arm, frame, part = entity.groups()
            with self.lock:
                return entity_trace(self.scene(name), arm, int(frame), unquote(part), memory=mode=='memory'), JSON
        match = re.fullmatch(r'/api/inspect/([\w-]+)/(index|(?:local|camera)/(\d{1,5})|map/([A-Z]+)|(?:pair|graph)/([A-Z]+)/(\d{1,5}))', path)
        if not match:
            raise KeyError('Unknown inspection path')
        name, action, frame, team, arm, step = match.groups()
        with self.lock:
            scene = self.scene(name)
            if action == 'index':
                data = scene.index_data()
                if name in self.assignment:
                    data['funnel'] = funnel(name)
                return data, JSON
            if action.startswith('local/'):
                n = int(frame)
                T, i = scene.frames[n]['local'], scene.index[n]
                return dict(points=cloud_rows(T, scene.samples(n), i),
                            cameras=[camera(T, i, scene.robots[i])], paths=[], edges=[]), JSON
            if frame:
                return scene.jpeg(scene.frames[int(frame)]), 'image/jpeg'
            if team:
                return scene.team(team), JSON
            if action.startswith('graph/'):
                n = int(step)
                data = scene.graph_data(arm,n)
                if arm in ('J','K',*scene.deferred,*scene.deferred.values()) and name in self.references:
                    event = scene.events[arm][n]
                    a,b = (scene.frames[event[k]]['id'] for k in ('q','t'))
                    add_references(data, self.references[name], a,b,name)
                    for preview in data.get('assignments', {}).values():
                        add_references(dict(preview, ranked=data['ranked']), self.references[name], a,b,name)
                return data, JSON
            n = int(step)
            data = scene.geometry(arm,n)
            if 'trees' in data and name in self.group_labels:
                event = scene.events[arm][n]
                ids = [scene.frames[event[k]]['id'] for k in ('q','t')]
                data['trees'] = [annotated_tree(tree,self.group_labels[name][key])
                                 for tree,key in zip(data['trees'],ids,strict=True)]
            return data, JSON


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--replay', type=Path, required=True, help='Coordinator recording for the main dashboard')
    parser.add_argument('--indoor', type=Path, help='E28 camera and features root')
    parser.add_argument('--runs', type=Path, help='E30 sealed indoor and twin predictions')
    parser.add_argument('--mazes', type=Path, help='E30 sealed maze predictions')
    parser.add_argument('--parts', type=Path, help='Optional paired E31 sealed predictions')
    parser.add_argument('--groups', type=Path, help='Optional E32 local groups and replay')
    parser.add_argument('--independent', type=Path, help='Optional E33 parts-first replay')
    parser.add_argument('--assignment', type=Path, help='Optional E34 matched assignment replay')
    parser.add_argument('--identities', type=Path, help='Optional E36 sealed shared IDs')
    parser.add_argument('--port', type=int, default=8768)
    args = parser.parse_args()
    if args.runs and not args.indoor:
        parser.error('Supply --indoor with --runs')
    sys.path.insert(0, str(APP))
    import crossmaps_collaborative
    inspector = Inspector(args.indoor, args.runs, args.mazes, parts=args.parts, groups=args.groups,
                          independent=args.independent, assignment=args.assignment, identities=args.identities)
    return crossmaps_collaborative.main(['--replay', str(args.replay), '--port', str(args.port)],
                                         inspection=inspector)


if __name__ == '__main__':
    raise SystemExit(main())

"""Decision-time telemetry and downstream, capture-labeled experiment scoring.

MatchEventLog is the only object written by the matcher. It knows no phase
or truth data and performs no I/O. BenchmarkReport is exclusively a consumer.
Both run under the coordinator's existing backend lock.
"""
import json
import math
from pathlib import Path
import time

import numpy as np


STAGES = ('proposed', 'checked', 'verified', 'auto_accepted')
SCORED = tuple(label + '_' + stage for stage in ('verified', 'auto_accepted')
               for label in ('correct', 'wrong', 'unscored'))
NEGATIVE_KINDS = ('alias_negative', 'separate_start')
KINDS = (*NEGATIVE_KINDS, 'transit', 'rendezvous')
TERMINAL = ('completed', 'failed', 'cancelled')


def number(value):
    return type(value) in (float, int) and math.isfinite(value) and value >= 0


class MatchEventLog:
    """Actual first transition for each unordered cross-rover frame pair.

    Bound by distinct pairs, not polling frequency or number of dashboard
    updates. Preserve firsts on overload, and explicitly report censoring.
    """
    def __init__(self, *, clock=time.monotonic, capacity=16384):
        self.clock, self.capacity = clock, capacity
        self.start = clock()
        self.pairs = {}
        self.first_drop = None
        self.drops = 0
        self.cutoff = None
        self.first_intervention = None

    def operator_command(self, action):
        if self.first_intervention is None and action in ('anchor', 'clear_anchor', 'accept_constraint',
                'reject_constraint', 'set_shadow_mode', 'accept_entity_link', 'unlink_entities'):
            self.first_intervention = (self.clock(), action)

    def mark(self, stage, source, target, measured=None):
        now = self.clock()
        if self.cutoff is not None and now > self.cutoff:
            return
        key = tuple(sorted((source['id'], target['id'])))
        row = self.pairs.get(key)
        if row is None:
            if len(self.pairs) >= self.capacity:
                self.drops += 1
                if self.first_drop is None:
                    self.first_drop = now
                return
            arrivals = [f.get('received_monotonic') for f in (source, target)]
            row = self.pairs[key] = dict(
                stamps=(source['stamp_ns'], target['stamp_ns']),
                receipt=max(arrivals) if all(number(t) for t in arrivals) else None,
                events={}, measurements={})
        if stage not in row['events']:
            row['events'][stage] = now
            if measured is not None and stage in ('verified', 'auto_accepted'):
                # Save each measurement in its actual direction even when
                # rediscovery reverses the proposal orientation.
                row['measurements'][stage] = (source['id'], target['id'], np.array(measured, copy=True))


class BenchmarkReport:
    def __init__(self, manifest, path, *, run_id):
        self.scenario = str(manifest['id'])
        self.appearance = str(manifest.get('appearance', 'unknown'))
        self.plan = [(item['id'], item['kind']) for item in manifest['phases']]
        if (not 1 <= len(self.plan) <= 32 or any(not isinstance(k, str) or not k or
                len(k) > 80 or v not in KINDS for k, v in self.plan)
                or len({k for k, _ in self.plan}) != len(self.plan)):
            raise ValueError('Invalid benchmark phase manifest')
        # A rendezvous is shared visibility *between rovers at that stop*, not
        # evidence of revisiting a previous stop. Old twins manifests predate
        # place_id; their two designated holds really were in the same gallery.
        self.places = {p['id']: p.get('place_id', 'gallery' if self.scenario == 'twin_rooms_v1' else p['id'])
                       for p in manifest['phases'] if p['kind'] == 'rendezvous'}
        if any(not isinstance(v, str) or not v or len(v) > 80 for v in self.places.values()):
            raise ValueError('Invalid rendezvous place identifier')
        self.path, self.run_id = Path(path), run_id
        self.experiment = {k: v for k, v in manifest.get('experiment', {}).items()
                           if isinstance(k, str) and len(k) <= 80 and
                           (type(v) in (int, bool) or isinstance(v, str) and len(v) <= 200 or
                            isinstance(v, float) and math.isfinite(v))}
        self.log = MatchEventLog()
        self.verdict = {}
        self.interrupted = False
        self.final = None

    def interrupt(self):
        """A map reset during a route invalidates this particular trial."""
        self.interrupted = True
        self.final = None

    def _load(self):
        if self.path.stat().st_size > 128*1024:
            raise ValueError('Route status exceeds size limit')
        route = json.loads(self.path.read_text())
        if (route['schema'] != 1 or route['run_id'] != self.run_id
                or route['scenario_id'] != self.scenario
                or route['status'] not in (*TERMINAL, 'waiting', 'driving', 'dwelling')):
            raise ValueError('Route status identity or state mismatch')
        windows = route['windows']
        if not isinstance(windows, list) or len(windows) > len(self.plan):
            raise ValueError('Too many route windows')
        previous_end = 0
        previous_wall = 0.
        for i, w in enumerate(windows):
            # Transit phases may intentionally have no dwell marker.
            plan_index = self.plan.index((w['id'], w['kind']))
            if i and plan_index <= self.plan.index((windows[i-1]['id'], windows[i-1]['kind'])):
                raise ValueError('Route phase order mismatch')
            start, end = w['start_ns'], w['end_ns']
            wall, stop = w['start_monotonic_s'], w['end_monotonic_s']
            if (type(start) is not int or start < previous_end or not number(wall)
                    or wall < previous_wall or (end is None) != (stop is None)
                    or (end is None and (i != len(windows)-1 or route['status'] in TERMINAL))
                    or (end is not None and (type(end) is not int or end < start
                                             or not number(stop) or stop < wall))):
                raise ValueError('Invalid route dwell interval')
            previous_end, previous_wall = end or start, stop or wall
        if route['status'] in TERMINAL:
            finish = route.get('finished_monotonic_s')
            if not number(finish) or finish < previous_wall:
                raise ValueError('Missing or invalid route decision cutoff')
        else:
            updated = route.get('updated_unix')
            if not number(updated) or not -1 <= time.time()-updated <= 10:
                raise ValueError('Stale/missing route heartbeat; live phase scoring unavailable')
        return route

    @staticmethod
    def _accum():
        return dict(counts={stage: 0 for stage in (*STAGES, *SCORED)},
                    first_wall_s={stage: None for stage in (*STAGES, *SCORED)},
                    first_capture_sim_s={stage: None for stage in (*STAGES, *SCORED)},
                    arrivals=[])

    @staticmethod
    def _add(bucket, stage, wall_elapsed, stamp_elapsed):
        bucket['counts'][stage] += 1
        first = bucket['first_wall_s'][stage]
        if first is None or wall_elapsed < first:
            bucket['first_wall_s'][stage] = wall_elapsed
            bucket['first_capture_sim_s'][stage] = stamp_elapsed

    def snapshot(self, truth, pose_error, truth_run=None, frames=()):
        if self.final is not None and not self.interrupted:
            return self.final
        summary = dict(schema=1, scenario_id=self.scenario, appearance=self.appearance, run_id=self.run_id,
                       experiment=self.experiment, status='waiting', phase_id=None, reason='Waiting for route runner',
                       planned_phases=[dict(id=k, kind=v, **({'place_id':self.places[k]} if k in self.places else {}))
                                       for k,v in self.plan],
                       complete_telemetry=self.log.drops == 0, dropped_events=self.log.drops, windows=[], overall=None)
        if self.interrupted or (truth_run is not None and truth_run != self.run_id):
            return dict(summary, status='invalid', complete_telemetry=False,
                        reason='Map reset or ground-truth run changed; start a fresh experiment')
        try:
            route = self._load()
        except FileNotFoundError:
            return summary
        except (OSError, KeyError, TypeError, ValueError, AttributeError) as exc:
            return dict(summary, status='invalid', reason=str(exc))
        summary.update(status=route['status'], phase_id=route.get('phase_id'), reason=str(route.get('reason', ''))[:500])
        cutoff = route.get('finished_monotonic_s') if route['status'] in TERMINAL else None
        if cutoff is not None:
            self.log.cutoff = cutoff
            # Drops after completion do not censor an earlier completed run.
            if self.log.first_drop is not None and self.log.first_drop > cutoff:
                summary.update(complete_telemetry=True, dropped_events=0)
        edit = self.log.first_intervention
        summary['protocol_clean'] = not edit or (cutoff is not None and edit[0] > cutoff)
        if not summary['protocol_clean']:
            summary['reason'] += f' · Operator command "{edit[1]}"; exclude from unattended comparisons.'
        global_bucket = self._accum()
        buckets = [self._accum() for _ in route['windows']]
        revisits = [self._accum() for _ in route['windows']]
        places = [self.places.get(w['id']) for w in route['windows']]
        for bucket, w in zip(buckets, route['windows']):
            bucket['retained_captures'] = {robot: sum(f['robot_id'] == robot and w['start_ns'] <= f['stamp_ns']
                and (w['end_ns'] is None or f['stamp_ns'] <= w['end_ns']) for f in frames)
                for robot in ('rover_a', 'rover_b')}
        for key, row in self.log.pairs.items():
            low, high = sorted(row['stamps'])
            def label(stamp):
                return next((i for i, w in enumerate(route['windows']) if w['start_ns'] <= stamp
                             and (w['end_ns'] is None or stamp <= w['end_ns'])), None)
            lower, upper = label(low), label(high)
            window_id = upper if lower == upper else None
            revisit = (lower is not None and upper is not None and lower != upper
                       and places[lower] is not None and places[lower] == places[upper])
            for stage, event_at in row['events'].items():
                if cutoff is not None and event_at > cutoff:
                    continue
                labels = [stage]
                if stage in ('verified', 'auto_accepted'):
                    score_key = (key, stage)
                    if score_key not in self.verdict and stage in row['measurements']:
                        source, target, measured = row['measurements'][stage]
                        if source in truth and target in truth:
                            distance, angle = pose_error(measured, np.linalg.inv(truth[target]) @ truth[source])
                            self.verdict[score_key] = distance <= .1 and angle <= 5.
                    label = ('unscored' if score_key not in self.verdict else
                             'correct' if self.verdict[score_key] else 'wrong')
                    labels.append(label + '_' + stage)
                groups = [(global_bucket, self.log.start, None)]
                if window_id is not None:
                    w = route['windows'][window_id]
                    if event_at >= w['start_monotonic_s']:
                        groups.append((buckets[window_id], w['start_monotonic_s'], (high-w['start_ns'])/1e9))
                if revisit:
                    w = route['windows'][upper]
                    if event_at >= w['start_monotonic_s']:
                        groups.append((revisits[upper], w['start_monotonic_s'], (high-w['start_ns'])/1e9))
                for bucket, origin, capture in groups:
                    for label in labels:
                        self._add(bucket, label, event_at-origin, capture)
                    if stage == 'proposed' and row['receipt'] is not None and row['receipt'] <= event_at:
                        bucket['arrivals'].append(event_at-row['receipt'])
        for bucket in (global_bucket, *buckets, *revisits):
            ages = bucket.pop('arrivals')
            percentiles = np.percentile(ages, [50, 95]).tolist() if ages else [None, None]
            bucket['proposal_receipt_latency_s'] = dict(samples=len(ages), p50=percentiles[0], p95=percentiles[1])
        summary.update(overall=global_bucket, windows=[dict(bucket, id=w['id'], kind=w['kind'],
                   place_id=places[i], revisit_prior_rendezvous=revisit if places[i] and places[i] in places[:i] else None,
                   status='open' if w['end_ns'] is None else 'closed' if w.get('completed') else 'interrupted',
                   start_ns=w['start_ns'], end_ns=w['end_ns'])
                   for i, (w, bucket, revisit) in enumerate(zip(route['windows'], buckets, revisits))])
        if cutoff is not None and not any(global_bucket['counts']['unscored_'+s] for s in ('verified','auto_accepted')):
            self.final = summary
        return summary

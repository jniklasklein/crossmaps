"""Causal retained-frame replay. Labels only enter the judge and named oracle."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import cv2
import numpy as np

from alignment_pairs import APP, SCORING, all_pairs, geometry, load_cutoff, read, sha
from collab_alignment_policy import AlignmentPolicy, RESEARCH_MODES
from collab_backend import Backend, plain
from collab_evaluation import error, rigid
from export_retained_maze import join_cutoff


def load_grid(path, identity, frames):
    grid = {}
    with path.open() as stream:
        header = json.loads(next(stream))
        if (header['identity'] != identity
                or header.get('generator') != sha(Path(__file__).with_name('alignment_pairs.py'))):
            raise ValueError('Pair cache is not bound to these inputs and verifier')
        for q,t in all_pairs(frames):
            line = stream.readline()
            if not line:
                raise ValueError('Incomplete pair grid')
            row = json.loads(line)
            if (row['source'],row['target']) != (q['id'],t['id']):
                raise ValueError('Pair grid order or membership mismatch')
            v = row['verification']
            for key in ('T_target_source','T_ransac_target_source','T_icp_target_source'):
                if key in v:
                    v[key] = rigid(v[key])
            if not isinstance(v['ok'],bool) or (v['ok'] and 'T_target_source' not in v):
                raise ValueError('Malformed check')
            grid[q['id'],t['id']] = v
        if stream.readline():
            raise ValueError('Unexpected extra pairs')
    return grid


def grade(delta):
    return delta[0] <= SCORING['max_translation_m'] and delta[1] <= SCORING['max_rotation_deg']


def ground_truth(run, frames, identity):
    path = run/'probe-keyframe-truth.json'
    frozen = read(path)
    join_cutoff(run.name,read(run/'probe-estimator-cutoff.json'),frozen,identity['cutoff'])
    poses = {}
    for f in frames:
        p = frozen['frames'][f['id']]
        if (p['robot'],p['stamp_ns']) != (f['robot_id'],f['stamp_ns']):
            raise ValueError('Label is for another robot or timestamp')
        poses[f['id']] = rigid(p['T_world_camera'])
    return poses


def opportunities(frames, grid, gt):
    positive = defaultdict(set)
    visible, eligible = set(), set()
    clouds = {f['id']:geometry.depth_points(f['depth'],f['K'],stride=SCORING['ray_stride'])[0]
              for f in frames}
    verified = overlap_pairs = 0
    for q,t in all_pairs(frames):
        a,b = q['id'],t['id']
        eligible.add(a)
        truth = np.linalg.inv(gt[b]) @ gt[a]
        if (geometry._visible_depth_score(clouds[a],truth,t)['overlap'] >= SCORING['min_directional_fraction']
                and geometry._visible_depth_score(clouds[b],np.linalg.inv(truth),q)['overlap'] >= SCORING['min_directional_fraction']):
            visible.add(a)
            overlap_pairs += 1
        check = grid[a,b]
        if check['ok']:
            verified += 1
            if grade(error(check['T_target_source'],truth)):
                positive[a].add(b)
    rows = dict(queries=len(frames), no_peer=len(frames)-len(eligible),
                low_overlap_no_hit=len(eligible-visible-positive.keys()),
                overlap_without_hit=len(visible-positive.keys()), verifiable=len(positive),
                verifiable_below_proxy=len(positive.keys()-visible), pairs=len(grid),
                overlap_pairs=overlap_pairs, verified=verified, correct=sum(map(len,positive.values())))
    return dict(positive),rows


class LoggedPolicy(AlignmentPolicy):
    def __init__(self, oracle=None):
        super().__init__()
        self.oracle = oracle
        self.ranks = {}
        self.ms = []

    def nominate(self, backend, query, mode, budget):
        q = query['id']
        start = time.perf_counter()
        if self.oracle is None:
            ranked,jobs = super().nominate(backend,query,mode,budget)
        else:
            ranked = [(k,1.) for k in sorted(self.oracle.get(q,())) if k in backend.keyframes]
            jobs = ranked[:budget]
        self.ms.append(1000*(time.perf_counter()-start))
        self.ranks[q] = [fid for fid,_ in ranked]
        return ranked,jobs


class Trial(Backend):
    """Run the native scheduler, loop state machine and pose graph, without UI or disk."""
    def __init__(self, cfg, mode, grid, oracle=None):
        if (mode == 'oracle') != (oracle is not None):
            raise ValueError('Only the diagnostic oracle may use truth')
        super().__init__(dict(cfg, retrieval_mode='content' if oracle is not None else mode,
                              perspective_checks=False, rendezvous_registration=False,
                              encounter_strict_retry=False, material_contradiction_veto=False))
        self.grid = grid
        self.checks = []
        self.alignment_policy = LoggedPolicy(oracle)

    def _validated(self, observation):
        # Already ingested: identical retained sensor arrays and descriptors, no map.
        f = dict(observation)
        self._cache_features(f)
        return f

    def _retention_decision(self, source, obs, last):
        return True,'fixed_cutoff'

    def _encode_frame(self, frame):
        return b''

    def snapshot(self):
        pass

    def _update_entities(self):
        pass

    def _rebuild_submap(self, submap):
        pass

    def _verify_pair(self, observation, target, mode):
        if mode != 'auto':
            raise ValueError('Unfrozen verifier mode')
        q,t = observation['id'],target['id']
        if (q,t) not in self.grid:
            q,t = t,q
            result = geometry._reverse_evidence(self.grid[q,t])
        else:
            result = dict(self.grid[q,t])
        self.checks.append((q,t))
        return result

    def step(self, frame):
        before = len(self.checks)
        self.ingest(frame)
        if frame['id'] not in self.keyframes or self.keyframes[frame['id']]['submap_id'] != frame['submap_id']:
            raise ValueError('Replay lost or regrouped a retained keyframe')
        if len(self.checks)-before > self.config['verifications_per_keyframe']:
            raise ValueError('Exceeded check quota')
        active = []
        for e in self.constraints.values():
            if e['kind']=='loop' and e['active']:
                a,b = e['source_frame'],e['target_frame']
                active.append((a,b) if (a,b) in self.grid else (b,a))
        worlds = {}
        if active:
            for src in self.sessions.values():
                k = src['keyframe_ids'][-1]
                f = self.keyframes[k]
                sm = self.submaps[f['submap_id']]
                if sm['aligned']:
                    worlds[k] = sm['T_world_submap'] @ f['T_submap_camera']
        return dict(q=frame['id'], s=frame['arrival_s'], checks=self.checks[before:],
                    active=active, poses=worlds)


def replay(frames, cfg, mode, grid, oracle=None):
    trial = Trial(cfg,mode,grid,oracle)
    steps = [trial.step(frame) for frame in frames]
    policy = trial.alignment_policy
    return steps,policy.ranks,policy.ms


def compare_latest(poses, gt):
    if len(poses) == 2:
        a,b = poses.keys()
        return error(np.linalg.inv(poses[b]) @ poses[a], np.linalg.inv(gt[b]) @ gt[a])


def hits(ranks, positive):
    return {str(k):sum(bool(targets.intersection(ranks.get(q,[])[:k])) for q,targets in positive.items())
            for k in (1,2,5)} if ranks else None


def elapsed(t):
    return round(t,3) if t is not None else None


def score(steps, ranks, ms, positive, grid, gt):
    start = next((x['s'] for x in steps if x['q'] in positive),None)
    def correct(pair):
        a,b = pair
        return b in positive.get(a,())
    checked,ever,immediate,covered = [],set(),set(),set()
    first_loop = first_pose = first_checked = None
    wrong_s, wrong_updates, aligned = 0.,0,0
    last_delta = None
    for i,x in enumerate(steps):
        checked.extend(x['checks'])
        for pair in x['checks']:
            if correct(pair):
                covered.add(pair[0])
                if x['q']==pair[0]:
                    immediate.add(pair[0])
                if first_checked is None:
                    first_checked = x['s']-start
        active = x['active']
        ever.update(active)
        if first_loop is None and any(map(correct,active)):
            first_loop = x['s']-start
        last_delta = compare_latest(x['poses'],gt)
        if last_delta is not None:
            aligned += 1
            if grade(last_delta):
                if first_pose is None and start is not None and x['s'] >= start:
                    first_pose = x['s']-start
            else:
                wrong_updates += 1
                if i+1<len(steps):
                    wrong_s += steps[i+1]['s']-x['s']
    if len(set(checked))!=len(checked) or not ever.issubset(checked):
        raise ValueError('Duplicate checks or unmeasured loop')
    def split(pairs):
        return dict(total=len(pairs), correct=sum(map(correct,pairs)))
    checked_good = {p for p in checked if correct(p)}
    return dict(hits_at_k=hits(ranks,positive), immediate_hits=len(immediate),
                scheduled_hits_by_end=len(covered), checks=len(checked),
                verified=split([p for p in checked if grid[p]['ok']]), ever_active=split(ever),
                correct_never_activated=len(checked_good-ever), withdrawn=len(ever-set(steps[-1]['active'])),
                final_active=split(steps[-1]['active']), first_correct_check_s=elapsed(first_checked),
                first_correct_constraint_s=elapsed(first_loop), first_in_tolerance_latest_pair_s=elapsed(first_pose),
                latest_pair_available_updates=aligned, latest_pair_outside_updates=wrong_updates,
                latest_pair_outside_s=elapsed(wrong_s),
                final_latest_pair_m_deg=None if last_delta is None else list(map(elapsed,last_delta)),
                policy_ms_p50_p95=[round(float(t),3) for t in np.percentile(ms,[50,95])] if ms else None)


def judge_radio(path, identity, grid, positive):
    sweep = read(path)
    if sweep['identity'] != identity:
        raise ValueError('Different wire replay inputs')
    expected = [Path(__file__).with_name(p) for p in ('benchmark_alignment_exchange.py','alignment_pairs.py')]
    expected.extend(APP/p for p in ('collab_object_retrieval.py','collab_retrieval_exchange.py'))
    if sweep['code'] != {p.name:sha(p) for p in expected}:
        raise ValueError('Different radio implementation')
    results = []
    for arm in sweep['results']:
        keys = ('mode','bps','budget','outages','deadline_s','wire_bytes','bytes_by_kind',
                'scheduled','missing_checks','fragment_retries','undelivered_messages',
                'byte_cap','admission','interrupted_bytes')
        row = {k:arm[k] for k in keys}
        if (sum(arm['bytes_by_kind'].values()) != arm['wire_bytes']
                or sum(arm['bytes_by_sender'].values()) != arm['wire_bytes']
                or arm['scheduled'] != len(arm['checks'])+arm['missing_checks']
                or [x['source'] for x in arm['queries']] != identity['order']
                or (arm['byte_cap'] is not None and arm['wire_bytes']>arm['byte_cap'])):
            raise ValueError('Invalid wire counts or cohort')
        requested = {(q['source'],t):q['time_s'] for q in arm['queries'] for t in q['targets']}
        if (len(requested)!=arm['scheduled'] or not requested.keys() <= grid.keys()
                or any(len(q['targets'])>arm['budget'] for q in arm['queries'])):
            raise ValueError('Invalid request order or budget')
        seen,good = set(),set()
        ok = correct = 0
        first = None
        for c in arm['checks']:
            a,b = c['source'],c['target']
            if (a,b) in seen or not requested.get((a,b),float('inf'))<=c['time_s']<=arm['deadline_s']:
                raise ValueError('Repeated or late check')
            seen.add((a,b))
            ok += grid[a,b]['ok']
            if b in positive.get(a,()):
                good.add(a)
                correct += 1
                first = c['time_s'] if first is None else min(c['time_s'],first)
        row.update(available_checks=len(seen),verified=ok,correct=correct,hit_queries=len(good),
                   first_correct_receipt_s=elapsed(first))
        results.append(row)
    return dict(code=sweep['code'],results=results)


def benchmark(run, evidence, pairs, out, radio=None, trace=None):
    cv2.setNumThreads(1)
    frames, cfg, identity = load_cutoff(run,evidence)
    grid = load_grid(pairs,identity,frames)
    gt = ground_truth(run,frames,identity)
    positive, summary = opportunities(frames,grid,gt)
    print(summary,flush=True)
    scripts = [Path(__file__),Path(__file__).with_name('alignment_pairs.py')]
    files = scripts+sorted(APP.glob('collab_*.py'))
    report = dict(identity=identity, truth=sha(run/'probe-keyframe-truth.json'), checks_sha=sha(pairs),
                  code={p.name:sha(p) for p in files},
                  config=Trial(cfg,'multicue',grid).config, opportunity=summary,
                  duration_s=elapsed(frames[-1]['arrival_s']), arms={})
    if radio:
        report['exchange'] = judge_radio(radio,identity,grid,positive)
    records = {}
    for mode in ('multicue',*RESEARCH_MODES,'oracle'):
        steps,ranks,ms = replay(frames,cfg,mode,grid,positive if mode=='oracle' else None)
        row = score(steps,ranks,ms,positive,grid,gt)
        print(mode,row['hits_at_k'],row['scheduled_hits_by_end'],row['ever_active'],
              row['first_correct_constraint_s'],flush=True)
        report['arms'][mode] = row
        if trace:
            records[mode] = dict(steps=steps,ranks=ranks)
    if report['code'] != {p.name:sha(p) for p in files}:
        raise ValueError('Estimator code changed during trial')
    if trace:
        with trace.open('x') as stream:
            json.dump(plain(records),stream,allow_nan=False)
    with out.open('x') as stream:
        json.dump(plain(report),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','evidence','pairs','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--radio',type=Path)
    parser.add_argument('--trace',type=Path)
    benchmark(**vars(parser.parse_args()))

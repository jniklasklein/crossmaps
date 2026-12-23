"""Time the E34 matcher kernel on the frozen 923 placements, not whole SLAM."""
import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
import assignment_audit34 as audit


def examples(args, name):
    """Match the blind audit inventory, not the eventual winning cameras."""
    old = audit.old
    seal, controls, digest = audit.inputs(args, name)
    if not controls:
        return
    root = audit.groups.folder(args, name)
    predictions = {k: old._read(root/(k+'.json'), seal['hashes'][k]) for k in ('G','S','CL')}
    trees = old._read(args.groups/name/'trees.json', digest)
    frames = old.load_scene(name, args.indoor, old.sim.RUNTIME, receipt=seal['inputs'])
    plan = old.Proposals(frames, predictions)
    hosts = {f['id']:f for f in frames}
    left, right = {}, {}
    for c in controls:
        q, t = c['q'], c['t']
        trace = plan.trace(q,t)
        if trace['reason'] != 'ranked':
            raise ValueError('Different search pose')
        T = np.linalg.inv(hosts[t]['local']) @ (trace['placement'] @ hosts[q]['local'])
        if q not in left:
            view = audit.groups.con.apply(old._raw(hosts[q]), trees[q], 'O')
            left[q] = audit.matcher.query(view).objects
        if t not in right:
            view = audit.groups.con.apply(old._raw(hosts[t]), trees[t], 'O')
            right[t] = audit.previous.compact(view)[1]
        yield left[q], right[t], T


def run(args):
    record = audit.inventory(args)
    if record != audit.old._read(args.output/'audit34/seal.json'):
        raise ValueError('Different experiment')
    arms = audit.ARMS
    samples = []
    for name in audit.old.SCENES:
        path = args.output/'audit34'/(name+'.json')
        checks = audit.old._read(path, record['recordings'][name])['checks']
        for values, check in zip(examples(args,name), checks, strict=True):
            # One warmup and three timed executions per method; rotate
            # method order so none consistently gets a warmer cache.
            ns = {arm:[] for arm in arms}
            for repeat in range(4):
                first = (len(samples) + repeat) % len(arms)
                for arm in arms[first:] + arms[:first]:
                    start = perf_counter_ns()
                    report = audit.matcher.correspond(*values, arm)
                    elapsed = perf_counter_ns() - start
                    if report.score != check['score'][arm]:
                        raise ValueError('Different support during timing')
                    if repeat:
                        ns[arm].append(elapsed)
            samples.append([np.median(ns[k])/1e6 for k in arms])
    return dict(placements=len(samples), milliseconds={
        arm:dict(zip(('median','p95'), np.percentile(col,[50,95])))
        for arm,col in zip(arms,np.array(samples).T,strict=True)})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('indoor','runs','mazes','parts','groups','independent','output'):
        cli.add_argument(key,type=Path)
    cv2.setNumThreads(1)
    print(json.dumps(run(cli.parse_args()),indent=2))

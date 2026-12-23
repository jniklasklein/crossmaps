"""Direct matcher and graph control, using the backend selected via PYTHONPATH.

Import the estimator *before* importing the experimental judge. This permits
an untouched pre-treatment copy of collab_*.py to act as the native baseline.
Only retained frames are replayed; camera-rate processing and idle work are
not reproduced. No checks are cached, labels joined only after both passes.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

import collab_backend as native
from benchmark_alignment import Trial, all_pairs, compare_latest, elapsed, grade, ground_truth, load_cutoff, sha
from collab_evaluation import error


class Direct(native.Backend):
    _validated = Trial._validated
    _encode_frame = Trial._encode_frame
    _retention_decision = Trial._retention_decision
    _update_entities = Trial._update_entities
    _rebuild_submap = Trial._rebuild_submap
    snapshot = Trial.snapshot
    step = Trial.step

    def __init__(self, cfg, frames):
        super().__init__(cfg)
        self.grid = {(q['id'],t['id']) for q,t in all_pairs(frames)}
        self.checks = []
        self.observed = {}

    def _check_candidate(self, candidate, basis):
        checked = super()._check_candidate(candidate,basis)
        if checked:
            a,b = candidate['source'],candidate['target']
            key = (a,b) if (a,b) in self.grid else (b,a)
            self.checks.append(key)
            self.observed[key] = (a,b,candidate['verification'])
        return checked


def direct(run, evidence, out, mode):
    cv2.setNumThreads(1)
    frames,cfg,identity = load_cutoff(run,evidence)
    if mode=='fixed':
        cfg = dict(cfg,perspective_checks=False,rendezvous_registration=False,
                   encounter_strict_retry=False,material_contradiction_veto=False)
    instance = Direct(cfg,frames)
    steps = [instance.step(f) for f in frames]
    gt = ground_truth(run,frames,identity)
    correct = set()
    ok = 0
    for key,(a,b,v) in instance.observed.items():
        if v['ok']:
            ok += 1
            if grade(error(np.asarray(v['T_target_source']),np.linalg.inv(gt[b]) @ gt[a])):
                correct.add(key)
    active = {k for x in steps for k in x['active']}
    result = dict(backend=sha(Path(native.__file__)), code=sha(Path(__file__)),
                  run=run.name,cutoff=identity['cutoff'],mode=mode,config=instance.config,
                  checks=len(instance.checks),verified=ok,correct=len(correct),
                  correct_queries=len({a for a,_ in correct}),ever_active=len(active),
                  correct_active=len(active.intersection(correct)),
                  first_correct_loop_receipt_s=next((elapsed(x['s']) for x in steps
                      if correct.intersection(x['active'])),None),
                  final_latest_pair_m_deg=compare_latest(steps[-1]['poses'],gt))
    print(run.name,{k:v for k,v in result.items() if k!='config'},flush=True)
    with out.open('x') as stream:
        json.dump(result,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','evidence','out'):
        parser.add_argument(name,type=Path)
    parser.add_argument('--mode',choices=('fixed','recorded'),default='recorded')
    direct(**vars(parser.parse_args()))

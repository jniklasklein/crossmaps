"""Paired follow-up: restore rendezvous refinement, using the same fixed checks."""
import argparse
import json
from pathlib import Path

import cv2

from benchmark_alignment import (APP, Trial, ground_truth, load_cutoff,
                                 load_grid, opportunities, score, sha)


def compare(run,evidence,pairs,out):
    cv2.setNumThreads(1)
    frames,cfg,identity = load_cutoff(run,evidence)
    grid = load_grid(pairs,identity,frames)
    report = dict(run=run.name,cutoff=identity['cutoff'],checks_sha=sha(pairs),
                  code={p.name:sha(p) for p in (Path(__file__),Path(__file__).with_name('benchmark_alignment.py'),
                        APP/'collab_alignment_policy.py', APP/'collab_backend.py', APP/'collab_rendezvous_registration.py')},
                  arms={})
    trials = {}
    for mode in ('multicue','hybrid'):
        backend = Trial(cfg,mode,grid)
        backend.config['rendezvous_registration'] = True
        steps,extra = [],[]
        for f in frames:
            steps.append(backend.step(f))
            pairs_used = set()
            for eid in backend.graph_status['rendezvous_refinement_edges']:
                e = backend.constraints[eid]
                k = e['source_frame'],e['target_frame']
                pairs_used.add(k if k in grid else k[::-1])
            extra.append(pairs_used)
        trials[mode] = steps,extra,backend.alignment_policy.ranks
    gt = ground_truth(run,frames,identity)
    positive,_ = opportunities(frames,grid,gt)
    for mode,(steps,extra,ranks) in trials.items():
        row = score(steps,ranks,[],positive,grid,gt)
        used = set.union(*extra)
        row.update(ever_extra=len(used), correct_extra=sum(t in positive.get(q,()) for q,t in used),
                   final_extra=len(extra[-1]))
        report['arms'][mode] = row
        print(mode,row,flush=True)
    with out.open('x') as stream:
        json.dump(report,stream,indent=2,allow_nan=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('run','evidence','pairs','out'):
        parser.add_argument(name,type=Path)
    compare(**vars(parser.parse_args()))

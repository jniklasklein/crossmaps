"""Blind, fixed-capture capacity control; never edit a recording or a running profile."""
import argparse
import json
from pathlib import Path
import time

from replay_part_links import load_inputs
from replay_part_groups import fresh_backend, graph
from score_recorded_shared_ids import summarize
from score_entities import load_cohort


def compare(folder):
    b,frames,_ = load_inputs(folder)
    if b.config['max_entities'] != 256: raise ValueError('Expected the 256-owner control')
    predictions = {}
    for cap in (256,512):
        arm = fresh_backend(b)
        arm.config = dict(b.config, max_entities=cap)
        start = time.monotonic()
        arm._update_entities()
        predictions[cap] = (graph(arm,folder.name,'empty_at_cutoff'),dict(arm.inferred_memberships),
                            round(time.monotonic()-start,3))
    cohort = load_cohort(folder, physical_surfaces=True, include_point_votes=True)
    arms = {}
    for cap,(snap,ids,elapsed) in predictions.items():
        s = summarize(cohort,snap,ids,True)
        arms[cap] = dict(seconds=elapsed,**{k:s[k] for k in ('effective_links','correct_named_links',
            'wrong_links','unscored_links','mixed_endpoint_links','furnishings','architecture')})
    a,z = (set(arms[k]['furnishings']['recovered_names']) for k in (256,512))
    return dict(run=folder.name,captures=len(frames),arms=arms,
                scope='Same frozen estimated poses and measurements; empty link history, no verifier budget or thresholds changed. Capacity includes the derived supplemental mask roster. Times are single measurements.',
                added_furnishings=sorted(z-a),lost_furnishings=sorted(a-z))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    value=json.dumps(compare(a.run.resolve()),indent=2,allow_nan=False)+'\n'
    with a.output.open('x') as out:out.write(value)

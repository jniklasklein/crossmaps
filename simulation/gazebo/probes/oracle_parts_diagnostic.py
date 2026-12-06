"""Scoring-only counterfactual: what if local instance membership were known?

NOT an estimator, parameter sweep, production score, or upper bound. Splitting
mixed tracks, regrouping clean fragments and giving unassigned points an ID
are intentionally different counterfactuals. No simulator labels leave this
process: the downstream matcher receives only opaque source-specific IDs and
the original estimated camera poses, appearances, and measured depth points.
All arms start with an empty shared graph at the same terminal capture cohort.
"""
import argparse
import hashlib
import json
from pathlib import Path

from replay_part_groups import APP, Backend, delayed_memberships, fresh_backend, graph, match_step, public_score
from score_entities import BACKGROUND, load_cohort, score_cohort


def oracle_ids(rows, base, include_unassigned):
    out = dict(base)
    for r in rows:
        key = (r['frame'], r['raw_sid'])
        if r['truth'] in (None, BACKGROUND) or (not include_unassigned and base.get(key, r['raw_eid']) is None):
            continue
        source_object = json.dumps([r['robot'], r['session'], r['truth']])
        out[key] = 'oracle_'+hashlib.sha256(source_object.encode()).hexdigest()[:24]
    return out


def evaluate(path):
    cohort = load_cohort(path)
    run = cohort['run_id']
    backend = Backend.replay(APP/'.runtime'/'collaboration'/('benchmark-'+run)/'evidence')
    if backend.config['shadow_mode'] or backend.entity_exclusions or any(l.get('operator_decision') for l in backend.entity_links.values()):
        raise ValueError('Requires automatic matching with no manual entity decisions')
    frame_ids = set().union(*(v.keys() for v in cohort['visibility'].values()))
    frames = sorted((backend.keyframes[k] for k in frame_ids),
                    key=lambda f:(f.get('received_monotonic',0), f['stamp_ns'], f['robot_id'], f['seq'], f['id']))
    base = delayed_memberships(frames)
    out = {}
    for arm, ids in [('baseline',base), ('oracle_existing_ids',oracle_ids(cohort['rows'],base,False)),
                     ('oracle_including_unassigned',oracle_ids(cohort['rows'],base,True))]:
        b = fresh_backend(backend)
        match_step(b,frames,ids)
        score = score_cohort(cohort,entity_ids=ids,identity_snapshot=graph(b,run,arm))
        out[arm] = public_score(score)['shared']
        out[arm]['current_proposals'] = score['collaborative']['current_proposals']
    return dict(run=run, frames=len(frames), kind='diagnostic_only_with_oracle_local_labels', arms=out)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+',type=Path)
    for run in p.parse_args().runs:
        print(json.dumps(evaluate(run),sort_keys=True,allow_nan=False),flush=True)

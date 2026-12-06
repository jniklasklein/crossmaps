"""Read-only five-capture entity memory comparison. Run once per saved maze.

Score two capture-selection policies on original local IDs at identical estimated
poses. Compare fresh decisions separately from identical historical decisions.
Never use post-route captures as if they had capture-time ground truth.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import time

from replay_part_groups import APP, fresh_backend, graph
from replay_part_links import audit_points, load_inputs, score_arm
from score_entities import load_cohort
from collab_backend import Backend


def predictor(source, diverse, saved, registry=None):
    b = fresh_backend(source)
    b.config = dict(b.config, entity_view_diversity=diverse)
    b.entity_links = copy.deepcopy(saved)
    b.entity_registry = copy.deepcopy(registry or {})
    return b


def effective_edges(snapshot):
    groups = {m['id']: g['id'] for g in snapshot['global_entities'] for m in g['members']}
    return sorted(e['id'] for e in snapshot['entity_links']
                  if e.get('state') == 'accepted' and e.get('active') and e.get('compatible_current')
                  and e.get('alignment_valid') and len(e['members']) == 2
                  and e['members'][0] in groups and groups[e['members'][0]] == groups.get(e['members'][1]))


def summary(score):
    accepted = score['accepted']
    objects = accepted['recovered_names']
    return dict(**accepted,
                furnishing_names=[n for n in objects if not n.startswith('architecture/')],
                named_surface_ids=[n for n in objects if n.startswith('architecture/')],
                confirmed_mixed_witnesses=sum(any(e['neighbor_spill'] for e in l['witness']['endpoints'])
                                              for l in score['links'] if l['effective']),
                pending=score['pending'], matcher_s=score['compute_s'])


def experiment(sim_dir):
    d = Path(sim_dir).resolve()
    b, frames, memberships = load_inputs(d)  # source-only estimator input; no model downloads.
    folder = APP/'.runtime'/'collaboration'/('benchmark-'+d.name)/'evidence'
    checkpoint_bytes = (folder/'state.json').read_bytes()
    checkpoint = json.loads(checkpoint_bytes)
    if checkpoint.get('entity_exclusions') or any(e.get('operator_decision') for e in checkpoint['entity_links'].values()):
        raise ValueError('Expected unattended simulation, not operator-overridden links')
    frozen = json.loads((d/'probe-keyframe-truth.json').read_bytes())
    terminal = frozen.get('identity_snapshot')
    seeds = {'fresh': {}}
    if terminal is not None:
        if terminal.get('run_id') != d.name or terminal.get('sample') != 'terminal':
            raise ValueError('Refusing to seed terminal decisions from a different sample')
        seeds['terminal_seeded'] = {e['id']: e for e in terminal['entity_links']}
    fixed = {}
    for name, seed in seeds.items():
        for diverse in (False, True):
            policy = name + ('_diverse' if diverse else '_recent')
            arm = predictor(b, diverse, seed)
            start = time.perf_counter()
            # Supply the original surfaces. An inferred/missing entity is not
            # direct recent evidence for a geometric contradiction.
            arm.keyframes = {f['id']: f for f in frames}
            arm._update_entities()
            if arm.inferred_memberships != memberships:
                raise RuntimeError('The policy changed local membership in a fixed-identity comparison')
            fixed[policy] = dict(snapshot=graph(arm, d.name, policy), elapsed_s=time.perf_counter()-start)

    # Distinct question: what would a dashboard get after parking? These
    # estimates use EVERY checkpoint capture (usually more than the truth sample).
    full = Backend.replay(folder)
    full_results = {}
    for diverse in (False, True):
        arm = predictor(full, diverse, checkpoint['entity_links'], checkpoint.get('entity_registry'))
        arm._update_entities()
        policy = 'diverse' if diverse else 'recent'
        full_results[policy] = effective_edges(graph(arm, d.name, policy))
    if (folder/'state.json').read_bytes() != checkpoint_bytes:
        raise ValueError('Checkpoint changed during comparison; retry on a stable recording')

    # Only the judge uses named Gazebo floor, separate wall instances and furnishing labels.
    cohort = load_cohort(d, physical_surfaces=True)
    points = audit_points(d, frames, fixed, physical_surfaces=True)
    scores = {p:summary(score_arm(cohort, memberships, result, points)) for p,result in fixed.items()}
    return dict(run=d.name, terminal_captures=len(frames), checkpoint_captures=len(full.keyframes),
                terminal_history_available=terminal is not None,
                checkpoint_sha256=hashlib.sha256(checkpoint_bytes).hexdigest(),
                terminal_scores=scores, full_checkpoint_seeded_unscored=full_results,
                scope=('Fixed checkpoint-optimized poses, not a causal trajectory replay. Includes named floor, '
                       'walls and furnishings. structure_only_links are unnamed background, not verified '
                       'physical instances. No truth is assigned to uncaptured parked frames.'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('maze_run', type=Path, nargs='+')
    print(json.dumps([experiment(d) for d in parser.parse_args().maze_run], indent=2, allow_nan=False))

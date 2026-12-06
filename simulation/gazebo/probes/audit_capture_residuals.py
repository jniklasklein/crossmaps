"""Offline terminal capture-RGBD residual veto; never changes production decisions.

Prefer measured first-acceptance witnesses frozen at terminal; older captures
can only be recomputed against the terminal estimated poses/captures. Those
two sample times are not interchangeable. Never import later parked witnesses.
"""
import argparse
from collections import Counter
import json
from pathlib import Path

from replay_part_links import APP, load_inputs
from collab_evaluation import _first_rgbd_witnesses
from collab_object_certificates import object_certificates


def disposition(pairs):
    if len(pairs) != 2 or any(r is None for r in pairs):
        return 'unknown'
    return 'veto' if all(n > .04 for r in pairs for n in r) else 'pass'


def audit(d):
    frozen = json.loads((d/'probe-keyframe-truth.json').read_bytes())
    if not frozen.get('estimator_cutoff_sha256'):
        raise ValueError('No terminal estimated-pose checkpoint')
    backend, _, _ = load_inputs(d)
    entities = backend._entity_evidence()
    objects = {k: e for k, e in entities.items() if not e['local_id'].startswith(('floor:', 'wall:', 'mask:part:'))}
    certs = {tuple(e['members']): e for e in object_certificates(backend, objects)}
    folder = APP/'.runtime'/'collaboration'/('benchmark-'+d.name)/'evidence'
    # Ground truth judges the already-frozen edge outcomes only.
    evaluation = json.loads((folder/'entity-evaluation.json').read_bytes())
    if evaluation['run_id'] != d.name:
        raise ValueError('Score is not bound to requested recording')
    judges = {r['link']: r['outcome'] for r in evaluation['collaborative']['link_results']}
    groups = {m['id']: g['id'] for g in frozen['identity_snapshot']['global_entities'] for m in g['members']}
    counts = {}; rows = []
    for e in frozen['identity_snapshot']['entity_links']:
        a, b = e['members']
        if not (e.get('active') and e.get('compatible_current') and e.get('alignment_valid') and
                e.get('confirmation_method') == 'capture_rgbd' and a in groups and groups[a] == groups.get(b)):
            continue
        if 'first_capture_rgbd_witnesses' in e:
            # A malformed archive must not be silently presented as a measurement,
            # or replaced by evidence from a different instant.
            witnesses = _first_rgbd_witnesses(e)
            source = 'recorded_at_acceptance' if witnesses else 'invalid_recorded_witness'
        else:
            c = certs.get(tuple(e['members']), {})
            witnesses = _first_rgbd_witnesses({'first_capture_rgbd_witnesses':c.get('capture_examples')})
            source = 'terminal_recomputed' if witnesses else 'terminal_not_reproduced'
        pairs = [w['median_residual_m'] for w in witnesses or ()]
        state = disposition(pairs)
        judge = judges[e['id']]
        counts.setdefault(judge, Counter())[state] += 1
        rows.append(dict(edge=e['id'], judge=judge, shadow=state, source=source,
                         median_cm=[[round(v*100,2) for v in r] if r else None for r in pairs]))
    return dict(run=d.name, scope='effective terminal capture_rgbd only', counts=counts, edges=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', type=Path, nargs='+')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    result = dict(rule='Reject iff both directed median nearest-point distances > 4 cm on both RGB-D corroborating pairs; missing evidence unknown/pass.',
                  witnesses='Prefer frozen, validated first automatic acceptance; recompute historical rows on terminal estimated geometry only. Different instants, not comparable. Not a rerun with alternative witness selection.',
                  runs=[audit(d.resolve()) for d in args.runs])
    payload = json.dumps(result, indent=2, allow_nan=False) + '\n'
    if args.output:
        args.output.write_text(payload)
    else:
        print(payload, end='')

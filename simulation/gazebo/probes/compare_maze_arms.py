"""Paired, whole-route shared-identity comparison, with a leave-one-area-out sensitivity.

The latter is an arithmetic sensitivity on the predictions of the same two
frozen mappers. It is not retraining, cross-validation, or a new test map.
"""
import argparse
import json
import re
from pathlib import Path

from whole_route_scorecard import FURNISHED, zone


def compare(stock, candidate):
    for key in ('clip_manifest_sha256', 'config_sha256'):
        if not re.fullmatch('[a-f0-9]{64}', stock.get(key, '')) or candidate.get(key) != stock[key]:
            raise ValueError(f'Cannot pair different inputs: {key}')
    for key in ('captures', 'feature_spaces', 'mask_channel', 'retention_policy'):
        if key not in stock or stock[key] != candidate.get(key):
            raise ValueError(f'Unpaired arm setting: {key}')
    a, b = [v['whole_route'] for v in (stock, candidate)]
    if not all(v['scope']['primary_eligible'] for v in (a, b)):
        raise ValueError('Primary results require a complete, verified route in both arms')
    if a['scope'] != b['scope'] or a['visibility_inventory'] != b['visibility_inventory']:
        raise ValueError('Different route coverage or visibility inventory')
    left, right = a['object_end_state'], b['object_end_state']
    if left.keys() != right.keys():
        raise ValueError('Different physical-object denominator')

    def changes(names):
        names = sorted(names)
        plus = [n for n in names if left[n] != 'shared' and right[n] == 'shared']
        minus = [n for n in names if left[n] == 'shared' and right[n] != 'shared']
        return dict(eligible=len(names), stock=sum(left[n] == 'shared' for n in names),
                    candidate=sum(right[n] == 'shared' for n in names), gained=plus,
                    lost=minus, net=len(plus) - len(minus))

    zones = sorted({zone(n) for n in left})
    furniture = {n for n in left if zone(n) in FURNISHED}
    furnished_zones = sorted({zone(n) for n in furniture})
    without = {z:changes(n for n in furniture if zone(n) != z) for z in furnished_zones}
    def context(v):
        groups = v['terminal_published_groups']
        obs = v['causal_instance_views']['global_views']
        return dict(trusted_local_on_both=v['global_objects']['bilateral_local'],
                    correct_groups=groups['agreeing'], wrong_groups=groups['wrong'], unknown_groups=groups['unknown'],
                    clean_camera_views=obs['clean_shared'], eligible_camera_views=obs['eligible_instance_views'],
                    conflicting_camera_views=obs['conflicting_published_support'],
                    mean_furnished_zone_recall=v['macro_furnished_zones']['mean_shared_recall'])
    data = [context(x) for x in (a, b)]
    if data[0]['eligible_camera_views'] != data[1]['eligible_camera_views']:
        raise ValueError('Different causal instance-view denominator')
    return dict(schema=1, clip_manifest_sha256=stock['clip_manifest_sha256'], config_sha256=stock['config_sha256'],
                captures=stock['captures'], all_objects=changes(left), furnishings=changes(furniture),
                by_object_zone={z:changes(n for n in left if zone(n) == z) for z in zones},
                furnishings_omitting_each_zone=without, stock=data[0], candidate=data[1],
                positive_net_even_omitting_any_one_furnished_zone=(
                    all(s['net'] > 0 for s in without.values()) if len(without) >= 2 else None),
                contrast_shared_score_reused_on_byte_identical_inputs=candidate.get('exact_input_reuse', False))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('stock', type=Path)
    p.add_argument('candidate', type=Path)
    p.add_argument('--out', required=True, type=Path)
    args = p.parse_args()
    result = compare(*(json.loads(path.read_bytes()) for path in (args.stock, args.candidate)))
    with args.out.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')

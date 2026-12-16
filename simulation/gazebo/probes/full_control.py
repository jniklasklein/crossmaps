"""Paired grid control. Preserve the frozen E16 images, membership and predictions."""
import argparse
import json
from pathlib import Path

from full_report import compact, load


def compare(before, after):
    if not before['pilot'] or not after['pilot']:
        raise ValueError('Compare excerpt controls only')
    if before['cohort'] != after['cohort']:
        raise ValueError('The selected pairs changed')
    for key in ('images.json','pairs.json','layout.npz'):
        if before['hashes'][key] != after['hashes'][key]:
            raise ValueError('Control input changed: '+key)
    for method, row in before['registration'].items():
        if not method.startswith('semantic_') and row != after['registration'][method]:
            raise ValueError('Control fit changed: '+method)
    left, right = (r['ranking']['scores'] for r in (before,after))
    if left['global']['ranks'] != right['global']['ranks']:
        raise ValueError('Whole-image rank changed')

    def hit(mode):
        return {k for k,r in mode['ranks'].items() if 1 <= r <= 5}
    def delta(a,b):
        if set(a['ranks']) != set(b['ranks']):
            raise ValueError('Mismatched queries')
        return dict(gained=len(hit(b)-hit(a)), lost=len(hit(a)-hit(b)))
    return dict(control=compact(before), expanded=compact(after),
                changed_top5={k:delta(left[k],right[k]) for k in left},
                compared_with_global={k:delta(right['global'],right[k]) for k in right})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('folder',type=Path)
    p = cli.parse_args().folder
    print(json.dumps(compare(load(p/'pilot-a.json'),load(p/'pilot-b.json')),indent=2))

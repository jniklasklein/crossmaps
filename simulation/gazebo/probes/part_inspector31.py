"""Join the frozen E31 part audit to E30 camera pairs for local display only.

Run *after* part_audit31 score. Never called by the mapper, scheduler or
verifier. The export contains verdicts only, not references or label images.
"""
import argparse
from collections import defaultdict
from pathlib import Path

import part_audit31 as audit


def export(indoor, runs, mazes, output, archives):
    seal = audit._read(output/'pairs.seal.json')['sha256']
    payload = audit._read(output/'pairs.json', seal)
    scores = audit._read(output/'parts.json')
    if (scores['seal'] != seal or scores['code'] != payload['code']
            or payload['code'] != audit._sources()
            or set(payload['recordings']) != set(audit.SCENES)):
        raise ValueError('Different audit or matching code')

    recordings, counts, scenes, refs = {}, {}, {}, {}
    cohorts = defaultdict(list)
    for name in audit.SCENES:
        folder = (mazes if name in audit.MAZE else runs) / name
        saved = payload['recordings'][name]
        receipt = audit._read(folder/'seal.json', saved['seal'])['inputs']
        checks = saved['checks']
        counts[name] = len(checks)
        rows = []
        if checks:
            frames = audit.load_scene(name, indoor, audit.sim.RUNTIME, receipt=receipt)
            rows, refs[name] = audit.assess(name, frames, receipt, checks, archives)
        scenes[name] = audit.summary(rows)
        if scenes[name] != scores['scenes'][name]:
            raise ValueError('Different score for '+name)
        cohorts[audit.cohort(name)].extend(rows)

        # Require a bijection on (camera pair, source part, target part).
        by_key = {(r['check'], r['a'], r['b']): r for r in rows}
        if len(by_key) != len(rows):
            raise ValueError('Duplicate part pair')
        cameras = set()
        recordings[name] = []
        for check in checks:
            q, t = check['q'], check['t']
            if (q, t) in cameras:
                raise ValueError('Repeated camera pair')
            cameras.add((q, t))
            verdicts = []
            for a, b, _, _ in check['rows']:
                row = by_key.pop((check['check'], a, b))
                verdicts.append({k: row[k] for k in ('a', 'b', 'geometry', 'label')})
            recordings[name].append(dict(q=q, t=t, rows=verdicts))
        if by_key:
            raise ValueError('Unbound judgments for '+name)
        print(name, len(checks), len(rows), flush=True)

    result = dict(seal=seal, code=audit._sources(), scenes=scenes, checks=counts,
                  references=refs, cohorts={k:audit.summary(v) for k,v in cohorts.items()},
                  sample=[r for r in cohorts['replica']
                          if r['scene']=='Apart-0' and r['check']==414])
    if result != scores:
        raise ValueError('Part scores do not reproduce the frozen report')
    return dict(seal=seal, recordings=recordings)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for key in ('indoor', 'runs', 'mazes', 'output'):
        cli.add_argument(key, type=Path)
    cli.add_argument('--archives', required=True, type=Path)
    args = cli.parse_args()
    audit._write(args.output/'labels.json', export(**vars(args)))

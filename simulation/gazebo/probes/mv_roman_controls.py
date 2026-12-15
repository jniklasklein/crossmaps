"""E13 street-object graph, unchanged, on the four historical twin drives."""
import argparse
import json
from pathlib import Path

import challenge_twins as twin
from mv_roman_replay import blind
from s3e_replay import ev, survey


def run(runtime,out):
    if out.exists():
        raise FileExistsError(out)
    baseline = Path(__file__).resolve().parents[1]/'baselines/object-guided-duo-20261215/twins.json'
    controls = json.loads(baseline.read_bytes())['cases']
    results = {}
    for trial in twin.RUNS:
        evidence = runtime/'archived-recordings'/('benchmark-'+trial)/'evidence'
        frames,windows,_ = twin._load(runtime/trial,evidence)
        for label,inputs in twin._slices(frames,windows):
            name = f"twin_{trial.split('-')[-1]}_{label}"
            selected,_ = survey(inputs)
            row = controls[name]
            if [f['id'] for f in selected]!=row['order']:
                raise ValueError('Different historical observations')
            cap = row['results']['first']['bytes']
            result = blind(selected,cap)
            results[name] = dict(cap=cap,result=result)
            print(name,result.get('primary',{}).get('tracks'),result.get('primary',{}).get('accepted'))
    with out.open('x') as stream:
        json.dump(ev.plain(results),stream,separators=(',',':'),allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runtime',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))

"""Join the final frozen predictions and references, never in the mapper process."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np

from indoor_study28 import SCENES, source, check
from indoor_predict28 import stream
from indoor_arms28 import read_predictions
from indoor_score28 import score_scene
from scene_replay27 import digest


def reference(name):
    if name.startswith('room'):
        import aria_adapter as aria
        aria.release_info(source(name))
        return {r: aria.load_reference(source(name)/f'agent_{j}'/'traj.txt')
                for j,r in enumerate(aria.ROBOTS)}
    import replica28
    return replica28.reference(source(name))


def evaluate(work):
    check()
    results, failures, seals = {}, {}, {}
    for name in SCENES:
        folder = work/name
        motion = json.loads((folder/'motion.json').read_bytes())
        if motion.get('status')=='lost' and any(a['resets'] for a in motion['agents']):
            failures[name] = {r['robot']: r['resets'] for r in motion['agents']}
            continue
        seal,_ = read_predictions(folder/'predictions')
        if stream(folder,images=False)[2] != seal['inputs']:
            raise ValueError('Inputs changed')
        seals[name] = digest(folder/'predictions/seal.json')
    for name, seal_hash in seals.items():
        folder = work/name
        frames,local,receipt = stream(folder,images=False)
        seal, predictions = read_predictions(folder/'predictions')
        if receipt != seal['inputs'] or digest(folder/'predictions/seal.json') != seal_hash:
            raise ValueError('Inputs or predictions changed')
        gt = reference(name)
        scores = score_scene(predictions, frames, local, gt)
        truth_hash = {k: sha256(np.array(v,dtype='<f8').tobytes()).hexdigest()
                      for k,v in gt.items()}
        scores.update(seal=seal_hash, reference=truth_hash, observations=seal['observations'],
                      predictions=seal['hashes'], audit=seal['audit'])
        results[name] = scores
        print(name, [(k,v['good_links'],v['full']['team_m']) for k,v in scores['arms'].items()])
    return dict(results=results, failures=failures, judge={n:digest(Path(__file__).with_name(n))
                for n in ('indoor_evaluate28.py','indoor_score28.py','scene_score27.py')})


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work',type=Path)
    cli.add_argument('--check',type=Path)
    args = cli.parse_args()
    scores = evaluate(args.work)
    if args.check:
        if scores != json.loads(args.check.read_bytes()):
            raise ValueError('Different scores')
    else:
        with (args.work/'scores.json').open('x') as out:
            json.dump(scores,out,allow_nan=False,indent=2,sort_keys=True)
            out.write('\n')

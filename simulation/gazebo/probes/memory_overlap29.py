"""Paired diagnostics. Read the original E28 or corrected E29 outputs."""
import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from indoor_evaluate28 import SCENES, check, stream, reference, read_predictions
from scene_score27 import summary, outcome, error


def paired(root, replay=None, cache=None):
    check()
    if (replay is None) != (cache is None):
        raise ValueError('Supply both the E29 replay and cache runs')
    scores = json.loads(((replay or root)/'scores.json').read_bytes())['results']
    control = json.loads((cache/'cache.json').read_bytes())['results'] if cache else {}
    arms = ('CL','QL') if cache else ('A','E')
    total = np.zeros(3, dtype=int)
    for name in SCENES:
        folder = root/name
        frames, _, receipt = stream(folder, images=False)
        if cache:
            preds = {}
            for arm, path, report in [('CL',cache,control), ('QL',replay,scores)]:
                body = (path/name/'seal.json').read_bytes()
                if sha256(body).hexdigest() != report[name]['seal']:
                    raise ValueError('Different prediction seal')
                seal = json.loads(body)
                raw = (path/name/(arm+'.json')).read_bytes()
                if (seal['hashes'][arm] != sha256(raw).hexdigest()
                        or seal['inputs'] != json.loads(json.dumps(receipt))):
                    raise ValueError('Different prediction or inputs')
                preds[arm] = json.loads(raw)
        else:
            seal, preds = read_predictions(folder/'predictions')
            if seal['inputs'] != receipt or seal['hashes'] != scores[name]['predictions']:
                raise ValueError(f'Changed inputs or predictions for {name}')
        gt = reference(name)
        truth = {f['id']: gt[f['robot_id']][f['index']] for f in frames}

        def grade(q, t, transform):
            return outcome(error(transform, np.linalg.inv(truth[t]) @ truth[q]), .10)

        data = {f['id']: f for f in frames}
        hits = {}
        for arm in arms:
            _, hits[arm] = summary(preds[arm], data, grade, truth)
            report = control if arm == 'CL' else scores
            if len(hits[arm]) != report[name]['arms'][arm]['hits']:
                raise ValueError(f'Different coverage for {name}/{arm}')
        a, e = (hits[arm] for arm in arms)
        counts = len(a & e), len(a - e), len(e - a)
        total += counts
        print(name, *counts)
    print(f'Both, {arms[0]} only, {arms[1]} only:', *total)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('--replay', type=Path)
    parser.add_argument('--cache', type=Path)
    paired(**vars(parser.parse_args()))

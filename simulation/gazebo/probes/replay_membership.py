"""Paired local-ID ablation; the estimator receives only retained local observations."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

from score_entities import APP, evaluate
sys.path.insert(0, str(APP))
from collab_membership import delayed_memberships


def run(sim_dir):
    truth = json.loads((sim_dir/'probe-keyframe-truth.json').read_text())
    folder = APP/'.runtime'/'collaboration'/('benchmark-'+sim_dir.name)/'evidence'
    frames = []
    # Only the frame selection comes from the fixed evaluation cohort. No
    # world poses, labels or instance geometry cross into delayed_memberships.
    for key in truth['frames']:
        if len(key) != 20 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError('Invalid frame key')
        with np.load(folder/f'frame-{key}.npz', allow_pickle=False) as f:
            frame = json.loads(str(f['metadata']))
            frame['T_local_camera'] = f['T_local_camera']
            for i,s in enumerate(frame['surfaces']):
                s['points_camera'] = f[f's{i}_points_camera']
                desc = f[f's{i}_dino']
                s['dino'] = desc if desc.size else None
            frames.append(frame)
    inferred = delayed_memberships(frames)
    arms = {}
    for label, ids in [('at_capture', {}), ('late_bound', inferred)]:
        score = evaluate(sim_dir, entity_ids=ids)
        arms[label] = {k:{'visible':v['visible_object_views'], 'with_entity':v['entity_object_views'],
                          'correct_pairs':v['entity_identity']['correct_pairs'],
                          'predicted_pairs':v['entity_identity']['predicted_same_pairs'],
                          'true_pairs':v['entity_identity']['true_same_pairs']}
                       for k,v in score['local'].items()}
    return dict(run_id=sim_dir.name, frames=len(frames), inferred_observations=len(inferred), arms=arms)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('sim_dir', type=Path)
    print(json.dumps(run(parser.parse_args().sim_dir), indent=2, allow_nan=False))

"""Independent offline judge for sensor-only instance proposals and shared IDs.

Position truth / SDF are read ONLY here. A matched piece of an object and a
good whole-instance mask are deliberately different measures. Matching walls
is useful but this benchmark has no per-wall IDs; two structure votes are not
proof that the SAME wall was identified. Nothing here writes the recording.
"""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from score_entities import APP, BACKGROUND, POLICY, classify, ratio
from object_truth import ObjectTruth


def label_run(run, physical_surfaces=False):
    run = Path(run)
    if not re.fullmatch(r'\d{8}-\d{6}-\d+', run.name):
        raise ValueError('Expected timestamped recording')
    manifest = json.loads((run / 'probe-keyframe-truth.json').read_bytes())
    folder = APP / '.runtime' / 'collaboration' / ('benchmark-' + run.name) / 'evidence'
    evaluation = json.loads((folder / 'evaluation.json').read_bytes())
    if not (manifest['run_id'] == evaluation['run_id'] == evaluation['benchmark']['run_id'] == run.name and
            0 < len(manifest['frames']) == manifest['associated'] == manifest['retained'] <= 2048):
        raise ValueError('Incomplete or mismatched recording')
    scene = ObjectTruth.from_sdf(run / 'world' / 'crossmaps_lab.sdf', physical_surfaces=physical_surfaces)
    frames, visible = {}, defaultdict(set)
    for fid, rec in manifest['frames'].items():
        if not re.fullmatch('[0-9a-f]{20}', fid):
            raise ValueError('Malformed frame ID')
        with np.load(folder / f'frame-{fid}.npz', allow_pickle=False) as f:
            meta = json.loads(str(f['metadata'].item()))
            robot = rec['robot']
            if (meta['id'], meta['robot_id'], meta['stamp_ns']) != (fid, robot, rec['stamp_ns']):
                raise ValueError('Capture identity/time mismatch')
            labels = scene.label(f['depth'], f['K'], rec['T_world_camera'], stride=POLICY['stride'])
        ids, counts = np.unique(labels[labels > 0], return_counts=True)
        visible[robot].update(scene.instances[int(i)] for i, n in zip(ids, counts)
                              if n >= POLICY['min_visible_fraction'] * labels.size)
        frames[fid] = (robot, labels)
    if set(visible) != {'rover_a', 'rover_b'}:
        raise ValueError('Expected both rovers')
    return frames, scene.instances, set.intersection(*visible.values())


def annotate(labels, mask, instances, sizes, robot):
    if mask.dtype != np.bool_ or labels.shape != mask.shape:
        raise ValueError('Expected registered native [::4, ::4] boolean mask')
    support = labels[mask]
    counts = np.bincount(support[support >= 0], minlength=len(sizes))
    votes = Counter({(instances[i] if i else BACKGROUND): int(counts[i]) for i in np.flatnonzero(counts)})
    truth, kind = classify(votes, len(support))
    area = len(support)
    # Include void mask pixels in the union; ambiguous borders cannot improve IoU.
    i = int(np.argmax(counts))
    inter = int(counts[i])
    n = int(sizes[i])
    other = sorted((v for t, v in votes.items() if t != BACKGROUND), reverse=True)
    return dict(robot_id=robot, truth=truth, kind=kind, purity=ratio(inter, sum(votes.values())),
                iou=ratio(inter, area + n - inter) or 0., coverage=ratio(inter, n) or 0.,
                neighbor_spill=len(other)>1 and other[1]>=max(6, .1*sum(votes.values())))


def judge_cache(cache, run, ground=None):
    frames, instances, shared = ground if ground is not None else label_run(run)
    annotations, supported, whole = {}, defaultdict(set), defaultdict(set)
    for fid, (robot, labels) in frames.items():
        sizes = np.bincount(labels[labels >= 0], minlength=max(instances)+1)
        with np.load(Path(cache) / Path(run).name / f'{fid}.npz', allow_pickle=False) as f:
            if str(f['frame_id'].item()) != fid or int(f['stride'].item()) != POLICY['stride']:
                raise ValueError('Mask record frame/stride mismatch')
            masks = f['masks']
        for j, mask in enumerate(masks):
            a = annotate(labels, mask, instances, sizes, robot)
            annotations[fid, str(j)] = a
            if a['truth'] in shared:
                supported[robot].add(a['truth'])
                if a['iou'] >= .5:
                    whole[robot].add(a['truth'])
    def both(v):
        return sorted(shared & v['rover_a'] & v['rover_b'])
    return annotations, shared, dict(any_part_both=both(supported), mask_iou50_both=both(whole),
                                     captures=len(frames), observations=len(annotations))


def score_predictions(predictions, annotations, shared):
    """Score candidate groups once per physical target, never once per mask.

    Same-frame masks don't supply independent votes. Missing/mixed labels
    remain in the output and the all-predictions precision denominator.
    """
    results, ids, seen_targets = [], set(), set()
    counts = Counter()
    for p in sorted(predictions, key=lambda x: (-float(x['score']), str(x['id']))):
        if p['id'] in ids or len(p['members']) != 2 or {m['robot_id'] for m in p['members']} != {'rover_a', 'rover_b'}:
            raise ValueError('Invalid cross-rover prediction')
        ids.add(p['id'])
        truths, whole, mixed_neighbors, conflicting, weak = [], [], False, False, False
        for m in p['members']:
            per_frame = defaultdict(list)
            for key in {(str(w['frame_id']), str(w['obs_id'])) for w in m['witnesses']}:
                a = annotations[key]
                if a['robot_id'] != m['robot_id']:
                    raise ValueError('Witness belongs to another rover')
                per_frame[key[0]].append(a)
            votes = Counter()
            frame_labels = set()
            for aa in per_frame.values():
                labels = {a['truth'] for a in aa if a['truth'] is not None}
                frame_labels |= labels
                if len(labels) == 1:
                    votes[next(iter(labels))] += 1
            t, n = votes.most_common(1)[0] if votes else (None, 0)
            if n < POLICY['min_majority'] * len(per_frame):
                t = None
            truths.append(t)
            whole.append(any(a['truth'] == t and a['iou'] >= .5 for aa in per_frame.values() for a in aa))
            mixed_neighbors |= any(a['neighbor_spill'] for aa in per_frame.values() for a in aa)
            conflicting |= len(frame_labels - {BACKGROUND}) > 1
            weak |= n < 2
        if None in truths:
            outcome = 'unscored'
        elif truths[0] != truths[1]:
            outcome = 'wrong'
        elif truths[0] == BACKGROUND:
            outcome = 'structure_only'
        elif truths[0] not in shared:
            outcome = 'outside_cohort'
        else:
            outcome = 'correct'
            if truths[0] in seen_targets:
                counts['duplicate_correct'] += 1
            seen_targets.add(truths[0])
        counts[outcome] += 1
        results.append(dict(id=p['id'], score=float(p['score']), state=p['state'], truth=truths, outcome=outcome,
                            both_mask_iou50=all(whole), neighbor_spill=mixed_neighbors,
                            conflicting_objects=conflicting, single_capture_on_either_side=weak))
    clean = {r['truth'][0] for r in results if r['outcome']=='correct' and not (r['neighbor_spill'] or r['conflicting_objects'])}
    whole = {r['truth'][0] for r in results if r['outcome']=='correct' and r['both_mask_iou50']}
    whole_clean = {r['truth'][0] for r in results if r['outcome']=='correct' and r['both_mask_iou50']
                   and not (r['neighbor_spill'] or r['conflicting_objects'])}
    return dict(shared_visible=len(shared), predictions=len(results), unique_correct=len(seen_targets),
                unique_clean=len(clean), unique_both_mask_iou50=len(whole), recall=ratio(len(seen_targets),len(shared)),
                outcomes=dict(counts), strict_unique_precision=ratio(len(seen_targets),len(results)),
                unique_clean_both_mask_iou50=len(whole_clean),
                unique_instance_f1=ratio(2*len(seen_targets),len(results)+len(shared)),
                strict_clean_whole_instance_f1=ratio(2*len(whole_clean),len(results)+len(shared)),
                target_precision=ratio(counts['correct'], counts['correct']+counts['wrong']),
                recovered=sorted(seen_targets), missing=sorted(shared-seen_targets), links=results)


def by_family(report, shared):
    def family(label):
        return ('floor' if label.startswith('architecture/floor/') else
                'wall' if label.startswith('architecture/wall/') else 'furnishing')
    found = set(report['recovered'])
    return {f:dict(recovered=len(found & targets), visible=len(targets),
                   recall=ratio(len(found & targets), len(targets)))
            for f in ('furnishing','wall','floor')
            for targets in [{k for k in shared if family(k)==f}]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--cache-root', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, nargs='+', required=True)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--physical-surfaces', action='store_true', help='Also score each distinct physical wall and floor slab')
    args = parser.parse_args()
    annotations, shared, support = judge_cache(args.cache_root, args.run, label_run(args.run,args.physical_surfaces))
    out = dict(schema=1, run_id=args.run.name, physical_surfaces=args.physical_surfaces,support=support, trials={})
    for path in args.predictions:
        raw = path.read_bytes()
        p = json.loads(raw)
        if p['run_id'] != args.run.name or path.name in out['trials']:
            raise ValueError('Run mismatch or duplicate submission')
        all_p = p['predictions']
        if any(x['state'] not in ('confirmed','provisional') for x in all_p):
            raise ValueError('Unknown state')
        out['trials'][path.name] = dict(sha256=hashlib.sha256(raw).hexdigest(),
            confirmed=score_predictions([x for x in all_p if x['state']=='confirmed'],annotations,shared),
            all=score_predictions(all_p,annotations,shared))
        for scope in ('confirmed','all'):
            v = out['trials'][path.name][scope]
            v['by_family'] = by_family(v, shared)
    if args.output:
        args.output.write_text(json.dumps(out, indent=2, allow_nan=False)+'\n')
    for k,v in out['trials'].items():
        print(k, {p:{f:v[p][f] for f in ('unique_correct','unique_both_mask_iou50','predictions','outcomes')} for p in ('confirmed','all')})


if __name__ == '__main__':
    main()

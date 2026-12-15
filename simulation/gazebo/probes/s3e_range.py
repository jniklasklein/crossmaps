"""Paired S3E range sensitivity probe. Run as a standalone offline process.

Change ONLY the maximum usable stereo depth in native verification. Keep
the 15 cm patch-spread test, ICP, reprojection, context and confirmation
rules, local odometry, survey, and peer ranking. The training/holdout split
is recomputed because it depends on depth eligibility. No range extension
in stored object features, witness planning/assessment or context guards.
"""
import argparse
from contextlib import contextmanager
from functools import partial, wraps
import inspect
import json
from pathlib import Path
from types import FunctionType
from unittest.mock import patch

import s3e_replay as e9
import collab_visual_matches as visual

# None = all finite stereo measurements. Never encode infinity in a report.
CAPS = (8, 12, 16, 24, None)
geometry = e9.ev.geometry


def report_name(cap):
    return 'range-full.json' if cap is None else f'range-{cap:02d}.json'


def _replace_upper_limit(fn, predicate, cap):
    """Clone one hash-checked function without editing its module or files."""
    code = fn.__code__
    if (inspect.getsource(fn).count(predicate) != 1
            or code.co_consts.count(8) != 1 or fn.__closure__):
        raise ValueError(f'Unexpected upper limit in {fn.__name__}')
    literals = tuple(cap if c == 8 else c for c in code.co_consts)
    return FunctionType(code.replace(co_consts=literals), fn.__globals__, fn.__name__, fn.__defaults__)


@contextmanager
def _range(cap):
    """Run only the RGB-D checks or their diagnostic with this range."""
    if cap not in CAPS:
        raise ValueError('Unregistered depth range')
    if cap == 8:
        yield
        return
    if cap is None:
        cap = float('inf')
    pixels = _replace_upper_limit(geometry._backproject_pixels, '(patch < 8)', cap)
    masks = _replace_upper_limit(e9._depth_masks, '(patch<8)', cap)
    if inspect.signature(geometry.depth_points).parameters['max_depth'].default != 8:
        raise ValueError('Unexpected native dense depth cap')
    points = partial(geometry.depth_points, max_depth=float(cap))
    # collab_pnp imports _backproject_pixels at call time for both PnP and
    # held-out support. Exit only after the joined worker pool has drained.
    with patch.object(geometry, '_backproject_pixels', pixels), \
         patch.object(geometry, 'depth_points', points), \
         patch.object(e9, '_depth_masks', masks):
        yield


def _scoped(fn, cap):
    @wraps(fn)
    def call(*args, **kwargs):
        with _range(cap):
            return fn(*args, **kwargs)
    return call


def _cache_pixels(fn):
    """Cache only depth-independent 2-D proposals, never seeds or fits."""
    pairs = {}

    @wraps(fn)
    def compute(a,b):
        key = (a['id'],b['id'])
        if key not in pairs:
            x,y,meta = fn(a,b)
            x.setflags(write=False)
            y.setflags(write=False)
            pairs[key] = (x,y,meta)
        return pairs[key]
    return compute


def _schedule(row):
    local = [j['pair'] for j in row['local_pairs']]
    if 'order' not in row:
        return local
    all_views = row['all_observations']
    return (local, row['order'], row['visits'],
            [row['results'][mode]['order'] for mode in ('full','cold')],
            [j['pair'] for j in all_views['pairs']],
            [j['pair'] for j in all_views['depth_audit']['sample']])


def sweep(frames, workers=4, geometry_only=False):
    """Yield the unmodified native control first, then the matched arms."""
    if len({f['id'] for f in frames}) != len(frames):
        raise ValueError('Expected unique immutable captures')
    with patch.object(geometry, '_orb_matches', _cache_pixels(geometry._orb_matches)), \
         patch.object(visual, 'visual_matches', _cache_pixels(visual.visual_matches)):
        for cap in CAPS:
            # Do not let the increased cap leak into the scene graph, e.g.
            # by wrapping the complete replay in the range experiment.
            with patch.object(e9,'verify',_scoped(e9.verify,cap)), \
                 patch.object(e9,'depth_audit',_scoped(e9.depth_audit,cap)):
                result = e9.replay(frames, workers, geometry_only)
            if cap == 8:
                reference = _schedule(result)
            elif _schedule(result) != reference:
                raise ValueError('Changed retrieval or control cohort')
            yield cap, result


def _summary(row):
    summary = dict(local=row['local'])
    if 'results' in row:
        all_views = row['all_observations']
        summary.update(all_observations={k:all_views[k] for k in
                       ('checks','verified','rejected_stage')},
                       audit=all_views['depth_audit']['totals'])
        for name, result in row['results'].items():
            summary[name] = {k:result[k] for k in ('checks','verified','certificates','coherent')}
            summary[name]['links'] = {k:len(v) for k,v in result['picks'].items()}
    return summary


def run(folder, output_directory, workers=4, geometry_only=False):
    if workers < 1:
        raise ValueError('Need at least one worker')
    output_directory.mkdir(parents=True, exist_ok=True)
    outputs = {cap:output_directory/report_name(cap) for cap in CAPS}
    index = output_directory/'summary.json'
    for path in [*outputs.values(),index]:
        if path.exists():
            raise FileExistsError(path)
    frozen = e9.policy()
    source = e9.ev.sha(Path(__file__))
    frames = e9.load(folder, features=not geometry_only)
    inputs = {f['id']:{k:f[k] for k in ('robot_id','stamp_ns','epoch',
              'input_sha256','feature_sha256') if k in f} for f in frames}
    rows = {}
    print(len(frames),'observations loaded',flush=True)
    for cap, result in sweep(frames, workers, geometry_only):
        if frozen != e9.policy() or source != e9.ev.sha(Path(__file__)):
            raise ValueError('Changed experiment source')
        packet = dict(scope=__doc__, control=(cap==8), max_verification_depth_m=cap,
                      config=e9.ev.CONFIG, verifier=e9.ev.VERIFY,
                      code={**frozen,'s3e_range.py':source}, inputs=inputs, **result)
        with outputs[cap].open('x') as out:
            json.dump(packet,out,allow_nan=False,separators=(',',':'))
            out.write('\n')
        name = 'full' if cap is None else str(cap)
        rows[name] = _summary(result)
        print(name,rows[name],flush=True)
    with index.open('x') as out:
        json.dump(dict(scope=__doc__, arms=rows),out,allow_nan=False,indent=2)
        out.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('output_directory',type=Path)
    parser.add_argument('--workers',type=int,default=4)
    parser.add_argument('--geometry-only',action='store_true',help='Only adjacent same-rover controls')
    run(**vars(parser.parse_args()))

"""Evaluate the given-pair task on the exact same centre images, never rank by GT."""
from functools import lru_cache
from itertools import combinations
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from kimera_direct import encode, decode, HEADER, REPLY
from kimera_trial import ev, CAP
from paired_objects import read_run
from paired_prepare import dumps, ORDER


def essential(source, target, Ks, Kt):
    """Estimate direction only. Scale is supplied exclusively by paired_score."""
    if len(source) < 5:
        return None

    def normalize(x, K):
        return (x - K[:2, 2]) / K.diagonal()[:2]
    a, b = normalize(source, Ks), normalize(target, Kt)
    pixel = 1. / np.mean([Ks[0, 0], Ks[1, 1], Kt[0, 0], Kt[1, 1]])
    E, mask = cv2.findEssentialMat(a, b, np.eye(3), method=cv2.RANSAC,
                                   prob=.99999, threshold=pixel)
    if E is None:
        return None
    best, count = None, 0
    for candidate in E.reshape(-1, 3, 3):
        n, R, t, _, _ = cv2.recoverPose(candidate, a, b, np.eye(3),
                                        distanceThresh=1e9, mask=mask.copy())
        if n > count:
            best, count = np.eye(4), n
            best[:3, :3], best[:3, 3] = R, t.ravel()
    return best


def pnp(source, target, depth, Ks, Kt):
    """Metric SuperGlue control: backproject source pixels, then robust PnP."""
    uv = np.rint(source).astype(int)
    z = depth[uv[:, 1], uv[:, 0]]
    keep = (z > 0) & np.isfinite(z)
    if keep.sum() < 6:
        return None
    xyz = (np.c_[source[keep], np.ones(keep.sum())] @ np.linalg.inv(Ks).T) * z[keep, None]
    ok, r, t, support = cv2.solvePnPRansac(xyz, target[keep], Kt, None,
                                            iterationsCount=1000, reprojectionError=3.,
                                            confidence=.999, flags=cv2.SOLVEPNP_EPNP)
    if not ok or support is None or len(support) < 6 or not np.isfinite([r, t]).all():
        return None
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = cv2.Rodrigues(r)[0], t.ravel()
    return T


def visual_models():
    # Upstream modules + checkpoints installed separately, not distributed.
    import torch
    from superpoint import SuperPoint
    from superglue import SuperGlue

    torch.set_num_threads(4)
    torch.manual_seed(2026)
    detector = SuperPoint(dict(max_keypoints=2048, nms_radius=3)).eval()
    matcher = SuperGlue(dict(weights='outdoor', sinkhorn_iterations=20)).eval()

    @torch.inference_mode()
    def features(image):
        grey = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        image = torch.tensor(grey, dtype=torch.float32)[None, None] / 255.
        result = detector(dict(image=image))
        return dict(image=image, **{k: torch.stack(v) for k, v in result.items()})

    @torch.inference_mode()
    def match(a, b):
        inputs = {k + str(i): v for i, d in enumerate((a, b)) for k, v in d.items()}
        selected = matcher(inputs)['matches0'][0].numpy()
        ok = selected >= 0
        return a['keypoints'][0].numpy()[ok], b['keypoints'][0].numpy()[selected[ok]]
    return features, match


def frame(root, centre):
    name = centre['name']
    with np.load(root / name / (centre['key']+'.npz'), allow_pickle=False) as data:
        return dict(id=centre['key'], robot_id=name, K=centre['K'],
                    rgb=data['rgb'], depth=data['depth'], stamp_ns=centre['t'])


def compare(root, pairs, out, names):
    requests = json.loads(pairs.read_bytes())
    if not requests or out.exists():
        raise ValueError('Need a pair list and fresh output')
    cv2.setNumThreads(1)
    runs = [read_run(root, name) for name in names]
    centres = {c['key']: c for run in runs for c in run['centres']}
    packets, traffic = {}, []
    for run in runs[1:]:
        for c in run['centres']:
            packets[c['key']] = encode(frame(root, c))
    for first, second in combinations(runs, 2):
        # Even though the protocol supplies test pairs, charge the full source
        # centre bank and reserve a reply for every possible pairing.
        sent = sum(HEADER + len(packets[c['key']]) for c in second['centres'])
        used = sent + len(first['centres'])*len(second['centres'])*REPLY
        if used > CAP:
            raise ValueError('Archive outside E15 cap')
        traffic.append(dict(runs=[first['name'], second['name']], archive=sent, bytes=used))
    extract, match = visual_models()

    @lru_cache(maxsize=24)
    def get(key, remote):
        f = decode(packets[key]) if remote else frame(root, centres[key])
        return f, extract(f['rgb'])

    rows = []
    with ev.worker_settings(len(centres)):
        for t, s in requests:
            target, ft = get(t, False)
            source, fs = get(s, True)
            cv2.setRNGSeed(2026)
            direct = ev.geometry.verify_rgbd(source, target, **ev.VERIFY)
            a, b = match(fs, ft)
            cv2.setRNGSeed(2026)
            direction = essential(a, b, source['K'], target['K'])
            cv2.setRNGSeed(2026)
            metric = pnp(a, b, source['depth'], source['K'], target['K'])
            fits = dict(direct=direct.get('T_target_source') if direct['ok'] else None,
                        sg_pnp=metric, sg_direction=direction)
            rows.append(dict(keys=[t, s], matches=len(a), reason=direct['reason'],
                             fits={name: dict(T=T) for name, T in fits.items()}))
            if len(rows) % 10 == 0:
                print(len(rows), '/', len(requests), flush=True)
    with out.open('x') as stream:
        stream.write(dumps(dict(inputs={run['name']: run['sha256'] for run in runs},
                                traffic=traffic, rows=rows)) + '\n')


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('root', type=Path)
    cli.add_argument('pairs', type=Path)
    cli.add_argument('out', type=Path)
    cli.add_argument('--names', nargs='+', choices=ORDER, default=ORDER)
    compare(**vars(cli.parse_args()))

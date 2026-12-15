"""Motion-only audit of a nominal camera reference; no place or anchor data.

Use one route at a time.  If Q is a local VIO camera and P the corresponding
nominal reference camera, the unknown fixed change of world cancels from
P_i^-1 P_j X = X Q_i^-1 Q_j.  X is a *right* correction: P_camera = P X.
This is an offline calibration diagnostic, never an inter-agent pose input.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


LAGS = (1, 3, 5)
BLOCKS = 5
ANGLE_RAD = .02
POSITION_M = .10


def motions(reference, vio, lags=LAGS):
    """Use only short relative motions. Preserve endpoints for block deletion."""
    if len(reference) != len(vio) or len(reference) <= max(lags) or min(lags) < 1:
        raise ValueError('Need aligned pose streams and valid capture lags')
    ij = np.array([(i, i + k) for k in lags for i in range(len(reference) - k)])
    arrays = []
    for poses in (reference, vio):
        p = np.asarray(poses, dtype=float)
        if (p.shape != (len(reference), 4, 4) or not np.isfinite(p).all()
                or not np.allclose(p[:, 3], [0., 0., 0., 1.])
                or not np.allclose(p[:, :3, :3].transpose(0, 2, 1) @ p[:, :3, :3],
                                   np.eye(3), atol=1e-5)
                or np.any(np.linalg.det(p[:, :3, :3]) < 0)):
            raise ValueError('Invalid SE(3) poses')
        arrays.append(np.linalg.inv(p)[ij[:, 0]] @ p[ij[:, 1]])
    return ij, *arrays


def residual(params, a, b):
    """Residuals in rad and metres, with optional VIO scale nuisance term."""
    R = Rotation.from_rotvec(params[:3]).as_matrix()
    t = params[3:6]
    scale = np.exp(params[6]) if len(params) == 7 else 1.
    Ra = a[:, :3, :3]
    Rb = b[:, :3, :3]
    error = (Ra @ R).transpose(0, 2, 1) @ (R @ Rb)
    delta = (Ra @ t - t) + a[:, :3, 3] - scale * (b[:, :3, 3] @ R.T)
    return Rotation.from_matrix(error).as_rotvec(), delta


def fit(a, b, scale=False):
    """Do not regularize weak directions towards any candidate calibration."""
    if len(a) < 6:
        raise ValueError('Too few motions')

    def func(p):
        r, t = residual(p, a, b)
        return np.column_stack((r / ANGLE_RAD, t / POSITION_M)).ravel()

    opt = least_squares(func, np.zeros(7 if scale else 6), loss='soft_l1')
    if not opt.success:
        raise ValueError('Hand-eye fit did not converge')
    return opt.x, opt.jac


def score(params, a, b):
    r, t = residual(params, a, b)
    return dict(angle_deg=float(np.rad2deg(np.sqrt(np.mean(np.sum(r*r, axis=1))))),
                translation_m=float(np.sqrt(np.mean(np.sum(t*t, axis=1)))))


def observability(jac):
    # Right singular vectors use radians and metres.  A weak direction of the
    # weighted Jacobian is not a statistical confidence interval.
    _, s, vt = np.linalg.svd(jac, full_matrices=False)
    # Component sensitivity after optimally compensating with all remaining
    # parameters. Exactly zero for individually unobservable directions.
    sensitivity = []
    for i, col in enumerate(jac.T):
        others = np.delete(jac, i, axis=1)
        projection = others @ np.linalg.lstsq(others, col, rcond=None)[0]
        sensitivity.append(float(np.linalg.norm(col - projection)))
    return dict(singular_values=s.tolist(), numerical_rank=int(np.linalg.matrix_rank(jac)),
                conditional_sensitivity=sensitivity,
                weakest_direction=vt[-1].tolist())


def transform(p):
    mat = np.eye(4)
    mat[:3, :3] = Rotation.from_rotvec(p[:3]).as_matrix()
    mat[:3, 3] = p[3:6]
    return mat


def coordinates(params):
    return np.r_[np.rad2deg(params[:3]), params[3:6], np.exp(params[6:])]


def diagnose(reference, vio, scale):
    ij, a, b = motions(reference, vio)
    p, jac = fit(a, b, scale)
    # Omit each contiguous block and all crossing motions. Evaluate within the
    # omitted block only. The folds are correlated, not independent samples.
    held = []
    estimates = []
    for block in np.array_split(np.arange(len(reference)), BLOCKS):
        train = (ij[:, 1] < block[0]) | (ij[:, 0] > block[-1])
        test = (ij[:, 0] >= block[0]) & (ij[:, 1] <= block[-1])
        if not np.any(test):
            raise ValueError('Too few poses for block validation')
        theta, _ = fit(a[train], b[train], scale)
        estimates.append(coordinates(theta))
        held.append(dict(first=int(block[0]), last=int(block[-1]), motions=int(test.sum()),
                         estimate=coordinates(theta).tolist(),
                         nominal=score(np.zeros(6), a[test], b[test]),
                         fitted=score(theta, a[test], b[test])))
    return dict(X=transform(p).tolist(), estimate=coordinates(p).tolist(),
                motion_count=len(a), observations=observability(jac),
                nominal=score(np.zeros(6), a, b), fitted=score(p, a, b),
                delete_block_sd=np.std(estimates, axis=0, ddof=1).tolist(), folds=held)


def load_route(folder, robot):
    adapter = json.loads((folder / 'adapter.json').read_bytes())
    rows = [r for r in adapter['robots'] if r['robot_id'] == robot]
    if len(rows) != 1:
        raise ValueError('Expected one route for selected robot')
    raw = (folder / 'reference.json').read_bytes()
    if sha256(raw).hexdigest() != adapter['reference_sha256']:
        raise ValueError('Reference checksum mismatch')
    labels = json.loads(raw)
    ids = []
    ref, vio = [], []
    for f in rows[0]['frames']:
        key = f['capture']
        if labels[key] is None:
            continue
        with np.load(folder / 'captures' / (key + '.npz')) as data:
            if str(data['robot']) != robot or data['source_stamp_ns'] != f['source_stamp_ns']:
                raise ValueError('Capture does not match adapter')
            vio.append(data['T_local_camera'])
        ids.append(key)
        ref.append(labels[key])
    if len(ids) != len(set(ids)) or len(ids) < 2 * BLOCKS:
        raise ValueError('Too few or repeated poses')
    digest = sha256(json.dumps(ids).encode() + np.asarray([ref, vio], '<f8').tobytes()).hexdigest()
    return dict(robot=robot, captures=len(ids), input_sha256=digest), ref, vio


def audit(data):
    meta, ref, vio = data
    return dict(**meta, lags=LAGS,
                units='rotation vector degrees, translation metres in nominal optical RDF; optional VIO scale',
                jacobian_units='rotation radians, translation metres; optional log scale',
                residual_scales=dict(angle_rad=ANGLE_RAD, position_m=POSITION_M),
                rigid=diagnose(ref, vio, False), free_scale=diagnose(ref, vio, True))


def freeze(rows):
    """Select stable effects only; do not estimate a joint map or apply scale.

    Two delete-block SDs are a stability heuristic, not a significance test.
    Reject a component if either fit suggests poor excitation, changing sign
    or a correction small relative to its sensitivity to block removal.
    """
    estimates = []
    active = np.ones(6, bool)
    for row in rows:
        for model in ('rigid', 'free_scale'):
            info = row[model]
            obs = info['observations']
            active &= np.asarray(obs['conditional_sensitivity'][:6]) > 1e-6 * obs['singular_values'][0]
            estimate = np.asarray(info['estimate'][:6])
            active &= np.abs(estimate) > 2 * np.asarray(info['delete_block_sd'][:6])
            estimates.append(estimate)
    active &= np.all(np.sign(estimates) == np.sign(estimates[0]), axis=0)
    # Equal weight per trajectory. The scale parameter only absorbs bias while
    # estimating X; it is not part of the rigid change of camera axes.
    p = np.where(active, np.mean(estimates[1::2], axis=0), 0.)
    return np.r_[np.deg2rad(p[:3]), p[3:]], active.tolist()


def transfer(source, target):
    """Validate a source-only fit against motions in the other route."""
    p, active = freeze([source])
    meta, ref, vio = target
    _, a, b = motions(ref, vio)
    return dict(source=source['robot'], target=meta['robot'], motions=len(a),
                active=active, estimate=coordinates(p).tolist(),
                nominal=score(np.zeros(6), a, b), fitted=score(p, a, b))


def run(folder, robot):
    if robot != 'pooled':
        return audit(load_route(folder, robot))
    a, b = [load_route(folder, owner) for owner in ('rover_a', 'rover_b')]
    left, right = audit(a), audit(b)
    p, active = freeze([left, right])
    return dict(X=transform(p).tolist(), active=active, estimate=coordinates(p).tolist(),
                convention='T_world_camera = T_world_nominal @ X, optical RDF, no scale correction',
                routes=[left, right], transfer=[transfer(left, b), transfer(right, a)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('robot', help='An adapter robot_id or pooled for both demo routes')
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    result = run(args.folder, args.robot)
    with args.out.open('x') as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write('\n')
    if args.robot == 'pooled':
        print('Pooled', result['estimate'], result['transfer'])
        raise SystemExit(0)
    for name in ('rigid', 'free_scale'):
        row = result[name]
        print(name, 'estimate', np.round(row['estimate'], 4), 'spread',
              np.round(row['delete_block_sd'], 4))
        print('Weakest', np.round(row['observations']['weakest_direction'], 4))
        print('Motion RMSE', row['nominal'], '->', row['fitted'])

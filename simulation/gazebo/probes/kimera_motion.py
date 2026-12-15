"""Single-robot offline wheel + optical IMU dead reckoning for Campus Outdoor.

Inputs are sensor readings only. No world poses, calibration from motion labels,
cross-agent alignment, depth or image data. Wheel odometry sets path length;
heading comes from the time integral of the bias-corrected RealSense gyro.
"""
import numpy as np
from scipy.integrate import cumulative_trapezoid
from scipy.spatial.transform import Rotation, Slerp

from roman_adapter import T_BODY_DEPTH, T_DEPTH_COLOR, local_origin


def _stream(rows, columns, t0):
    rows = np.asarray(rows, dtype=float)
    if (rows.ndim != 2 or rows.shape[1] != columns or len(rows) < 2
            or not np.isfinite(rows).all()):
        raise ValueError('Missing or invalid sensor measurements')
    t = (rows[:, 0] - t0) * 1e-9
    order = np.argsort(t, kind='stable')
    keep = order[np.r_[True, np.diff(t[order]) > 0]]
    if len(keep) < 2:
        raise ValueError('Sensor clock did not advance')
    return t[keep], rows[keep]


def _wheel_delay(u, odom):
    """Estimate rolling-mean twist delay from same-wheel positions, never labels.

    Compare signed increments over one second while speed changes. Discard
    stationary windows and apply no shift unless lag improves median agreement.
    """
    quat = odom[:, 4:8]
    if np.any(np.abs(np.linalg.norm(quat, axis=1) - 1.) > .01):
        return 0.
    heading = Rotation.from_quat(quat).as_matrix()[:, :2, 0]
    dx = np.sum(np.diff(odom[:, 1:3], axis=0) * heading[1:], axis=1)
    distance = np.r_[0., np.cumsum(dx)]
    speed = odom[:, 8]
    integrated = cumulative_trapezoid(speed, u, initial=0.)
    i = np.flatnonzero(u + 1.25 <= u[-1])
    j = np.searchsorted(u, u[i] + 1.)
    keep = np.abs(speed[j] - speed[i]) >= .3
    i, j = i[keep], j[keep]
    if len(i) < 30:
        return 0.
    deltas = np.arange(21) * .01
    errors = []
    for lag in deltas:
        end = np.interp(u[j] + lag, u, integrated)
        start = np.interp(u[i] + lag, u, integrated)
        errors.append(np.median(np.abs(distance[j] - distance[i] - (end - start))))
    best = int(np.argmin(errors))
    return float(deltas[best]) if errors[best] < .8 * errors[0] else 0.


def _gravity_rotation(up):
    """Shortest rotation from measured specific force to world +Z."""
    up = np.asarray(up, float)
    norm = np.linalg.norm(up, axis=-1, keepdims=True)
    if np.any((norm < 5.) | (norm > 15.)):
        raise ValueError('Check IMU acceleration scale')
    v = up / norm
    axis = np.cross(v, [0., 0., 1.])
    length = np.linalg.norm(axis, axis=-1)
    if np.any((length < 1e-9) & (v[..., 2] < 0)):
        raise ValueError('Inverted accelerometer')
    angle = np.arctan2(length, v[..., 2])
    return Rotation.from_rotvec(axis * (angle / np.maximum(length, 1e-10))[..., None]).as_matrix()


def _gyro(t, gyro, bias):
    steps = .5 * (gyro[1:] + gyro[:-1] - 2 * bias) * np.diff(t)[:, None]
    rotations = np.empty((len(t), 3, 3))
    rotations[0] = np.eye(3)
    for i, dR in enumerate(Rotation.from_rotvec(steps).as_matrix()):
        rotations[i+1] = rotations[i] @ dR
    return rotations


def _orientation(t, imu, speed, turn):
    gyro, accel = imu[:, 1:4], imu[:, 4:7]
    quiet = ((np.abs(speed) < .005) & (np.abs(turn) < .005)
             & (np.linalg.norm(gyro, axis=1) < .04)
             & (np.abs(np.linalg.norm(accel, axis=1) - 9.81) < .6))
    # Require stationary runs of at least one second, not individual samples
    # at a direction reversal. Use a mean: gyro outputs are quantized.
    edges = np.flatnonzero(np.diff(np.r_[False, quiet, False]))
    still = np.zeros(len(t), bool)
    for start, end in edges.reshape(-1, 2):
        if t[end-1] - t[start] >= 1.:
            still[start:end] = True
    bias = gyro[still].mean(axis=0) if still.any() else np.zeros(3)
    raw = _gyro(t, gyro, bias)
    # Estimate up using the gyro-transported acceleration over a centred 3 s
    # window. Subtract wheel velocity change to avoid banking during turns.
    acc = np.einsum('nij,nj->ni', raw, accel)
    integral = cumulative_trapezoid(acc, t, axis=0, initial=0.)
    velocity = speed[:, None] * (raw @ T_BODY_DEPTH[:3, 2])
    i = np.searchsorted(t, t - 1.5)
    j = np.searchsorted(t, t + 1.5, side='right') - 1
    gravity = ((integral[j] - integral[i]) - (velocity[j] - velocity[i])) / (t[j] - t[i])[:, None]
    # First level the arbitrary initial IMU frame; later corrections are small.
    level = _gravity_rotation(gravity[0])
    R = _gravity_rotation(gravity @ level.T) @ level @ raw
    info = dict(gyro_bias_rad_s=bias.tolist(), stationary_samples=int(still.sum()),
                stationary_s=float(np.sum(np.diff(t) * still[1:] * still[:-1])),
                mean_specific_force=accel.mean(axis=0).tolist())
    return R, info


def poses(stamps, odom, imu):
    """Return local Z-up camera matrices and JSON diagnostics for one stream.

    stamps: ns. odom: ns, x,y,z, qx,qy,qz,qw, vx,wz. imu: ns, gx,gy,gz, ax,ay,az.
    """
    s = np.asarray(stamps, dtype=float)
    if s.ndim != 1 or len(s) == 0 or not np.isfinite(s).all() or np.any(np.diff(s) <= 0):
        raise ValueError('Invalid camera timestamps')
    t, imu = _stream(imu, 7, s[0])
    u, odom = _stream(odom, 10, s[0])
    s = (s - s[0]) * 1e-9
    edge = max(0., t[0], u[0], s[-1] - t[-1], s[-1] - u[-1])
    gaps = [float(np.diff(a).max()) for a in (u, t)]
    if edge > .05 or max(gaps) > .25:
        raise ValueError(f'Uncovered interval: endpoint {edge:.3f}s, sensor gaps {gaps}')
    delay = _wheel_delay(u, odom)
    speed = np.interp(t + delay, u, odom[:, 8])
    turn = np.interp(t + delay, u, odom[:, 9])
    R, info = _orientation(t, imu, speed, turn)
    # Integrate signed wheel speed only in the horizontal driving direction.
    # Initial vehicle heading and absolute wheel odometry are deliberately ignored.
    forward = (R @ T_BODY_DEPTH[:3, 2])[:, :2]
    norm = np.linalg.norm(forward, axis=1)
    if norm.min() < .5:
        raise ValueError('Check forward camera axes')
    velocity = forward * (speed / norm)[:, None]
    xy = cumulative_trapezoid(velocity, t, axis=0, initial=0.)
    body = np.tile(np.eye(4), (len(s), 1, 1))
    body[:, :3, :3] = Slerp(t, Rotation.from_matrix(R))(s.clip(t[0], t[-1])).as_matrix()
    body[:, :2, 3] = np.stack([np.interp(s, t, x) for x in xy.T], axis=1)
    camera = body @ T_BODY_DEPTH @ T_DEPTH_COLOR
    camera = local_origin(camera[0], .40) @ camera
    info.update(method='wheel forward speed + optical gyro, centred gravity, planar travel',
                wheel_twist_delay_s=delay,
                velocity_end_hold_s=float(max(0., s[-1] + delay - u[-1])),
                endpoint_clamp_s=float(edge), max_gap_odom_imu_s=gaps,
                odom_samples=len(u), imu_samples=len(t), duration_s=float(s[-1]),
                path_m=float(np.linalg.norm(np.diff(camera[:, :2, 3], axis=0), axis=1).sum()),
                wheel_heading_change_rad=float(np.trapz(turn, t)),
                imu_heading_change_rad=float(np.diff(np.unwrap(np.arctan2(forward[:, 1], forward[:, 0]))).sum()))
    return camera, info

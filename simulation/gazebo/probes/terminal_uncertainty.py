"""E7 camera-loop residuals using only local motion and pairwise RGB-D fits.

The maze calibration fixes nominal translation and yaw diffusion. There is
no input for a test arm's corruption strength. Motion is measured from the
poses available to the estimator, not from the unperturbed flight path.
"""
import math

import numpy as np

from terminal_drift import XY_SIGMA_M, YAW_SIGMA_RAD, _motion


BASE_M = .18
CAP_M = .50
ANGLE_RAD = math.radians(7.)
CHI2_95_3 = 7.814727903251179
# Camera coordinates of local +Z, i.e. T_local_camera[2, :3] in this survey.
OPTICAL_UP = (0., -1., 0.)


def cumulative_cost(frames):
    """Motion units since each rover's first receipt; include unsent poses."""
    state = {}
    costs = np.zeros(len(frames))
    for i, frame in enumerate(frames):
        rover = frame["robot_id"]
        pose = np.asarray(frame["T_local_camera"], dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Expected finite 4x4 local poses")
        if rover in state:
            previous, cost = state[rover]
            costs[i] = cost + sum(_motion(previous, pose))
        state[rover] = pose, costs[i]
    return costs


def residuals(steps, costs, up=OPTICAL_UP, *, base_m=BASE_M):
    """Return translation (m), rotation (rad), normalized translation squared.

    steps[..., i, :, :] is T_camera_i_camera_(i+1), multiplied left to
    right around a simple loop. costs[..., i, :] is [U_i, U_(i+1)] for
    an intra-rover step, [0, 0] for a measured inter-rover fit. One local
    step per independent rover. Batch dimensions precede the step axis.
    Pass one common gravity vector in the starting camera's coordinates.

    We assign the legacy translation radius to the 95% ellipsoid of an
    isotropic 3D fit residual. Only horizontal variance grows. This is a
    first-order gate, not a calibrated probability of correct association.
    """
    steps = np.asarray(steps, dtype=float)
    costs = np.asarray(costs, dtype=float)
    up = np.asarray(up, dtype=float)
    if (steps.ndim < 3 or steps.shape[-2:] != (4, 4) or not steps.shape[-3]
            or costs.shape[-2:] != (steps.shape[-3], 2)):
        raise ValueError("Expected steps [...,K,4,4] and costs [...,K,2]")
    if (not np.isfinite(steps).all() or not np.isfinite(costs).all() or np.any(costs < 0)
            or not math.isfinite(base_m) or base_m <= 0):
        raise ValueError("Expected finite transforms, nonnegative costs and positive base")
    if up.shape != (3,) or not np.isclose(up @ up, 1.):
        raise ValueError("Expected unit camera up vector")
    costs = np.broadcast_to(costs, steps.shape[:-2] + (2,))

    # Project the measured camera positions into a common horizontal plane.
    x = np.eye(3)[np.argmin(np.abs(up))]
    x -= up * (up @ x)
    x /= np.linalg.norm(x)
    plane = np.stack((x, np.cross(up, x)), axis=1)
    p = np.empty((*steps.shape[:-3], steps.shape[-3] + 1, 2))
    p[..., 0, :] = 0.
    for i, step in enumerate(np.moveaxis(steps, -3, 0)):
        pose = step if i == 0 else pose @ step
        p[..., i+1, :] = pose[..., :3, 3] @ plane
    delta = pose[..., :3, 3]
    distance = np.linalg.norm(delta, axis=-1)
    trace = np.trace(pose[..., :3, :3], axis1=-2, axis2=-1)
    angle = np.arccos(np.clip((trace - 1.) / 2., -1., 1.))

    # x_i and x_j below denote positions, J is the 90° planar rotation.
    # Departure yaw rotates the downstream endpoint by -J(x_end-x_i);
    # arrival yaw contributes +J(x_end-x_j). Their common Brownian prefix
    # therefore rotates only the i→j baseline. The independent increment
    # rotates the tail from the *later in time* camera, in either direction.
    a, b = costs[..., 0], costs[..., 1]
    gap = np.abs(b - a)
    baseline = np.diff(p, axis=-2)
    later = np.where((b >= a)[..., None], p[..., 1:, :], p[..., :-1, :])
    tail = p[..., -1:, :] - later
    # Combine the squared gate radius with χ²-scaled process covariance.
    # J(x,y)=(-y,x); compute just the symmetric 2x2 entries for each loop.
    isotropic = base_m**2 + CHI2_95_3 * XY_SIGMA_M**2 * gap.sum(axis=-1)
    common = np.minimum(a, b)

    def product(i, j):
        return CHI2_95_3 * YAW_SIGMA_RAD**2 * np.sum(
            common * baseline[..., i] * baseline[..., j] + gap * tail[..., i] * tail[..., j],
            axis=-1)

    xx, yy, xy = isotropic + product(1, 1), isotropic + product(0, 0), -product(0, 1)
    dx, dy = p[..., -1, 0], p[..., -1, 1]
    planar = (yy*dx*dx + xx*dy*dy - 2*xy*dx*dy) / (xx*yy - xy*xy)
    normalized_squared = planar + ((delta @ up) / base_m)**2
    return distance, angle, normalized_squared


def check(steps, costs, up=OPTICAL_UP, *, base_m=BASE_M, cap_m=CAP_M, angle_rad=ANGLE_RAD):
    """One camera origin per loop. Hard translation cap and full SO(3) bound."""
    distance, angle, squared = residuals(steps, costs, up, base_m=base_m)
    return (distance <= cap_m) & (angle <= angle_rad) & (squared <= 1.)

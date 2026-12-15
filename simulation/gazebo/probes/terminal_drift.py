"""Replay a synthetic localization residual; CLI refits its scale on separate maze runs.

The terminal is a sequence of camera visits, not a continuous navigation log.
Carry error through jumps using the observed chord and shortest heading change,
without inventing a path, speed, loop closure, or a rendezvous reset. This is
an extrapolation of maze-scale post-localization errors, not wheel odometry.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


MAZE_RUNS = (
    "20261129-124043-21109", "20261129-135930-25713", "20261130-112831-46640",
    "20261130-132824-53854", "20261130-133838-55392",
)
# Fixed before evaluating terminal outcomes. No calibration data needed for replay.
XY_SIGMA_M = 0.006230035389174871  # per horizontal axis / sqrt(motion unit)
YAW_SIGMA_RAD = 0.00210561647195244


def _motion(a, b):
    """One unit per metre or radian (similar totals on the maze trajectories)."""
    distance = np.linalg.norm(b[:2, 3] - a[:2, 3])
    # Optical cameras point along +Z; also support planar base poses (+X).
    k = 2 if np.linalg.norm(a[:2, 2]) > 1e-6 else 0
    u, v = a[:2, k], b[:2, k]
    turn = abs(math.atan2(u[0]*v[1] - u[1]*v[0], u @ v))
    return distance, turn


def drift(frames, seed, scale=1.):
    """Copy receipt-ordered frames, changing only T_local_camera.

    Apply once to the complete sequence *before* restricting visual contacts.
    The rover streams are independent of each other's sampling/order. XY and
    yaw are random walks at the camera centre: a heading residual rotates the
    view, not its origin about an arbitrary local-map anchor.
    """
    if not math.isfinite(scale) or scale < 0:
        raise ValueError("Drift scale must be finite and nonnegative")
    streams = {}
    result = []
    sigma = scale * np.array([XY_SIGMA_M, XY_SIGMA_M, YAW_SIGMA_RAD])
    for f in frames:
        rover = f["robot_id"]
        pose = np.asarray(f["T_local_camera"], dtype=float)
        if pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError("Expected finite 4x4 local poses")
        out = pose.copy()
        if scale:
            if rover not in streams:
                # Stable even if Python hash randomization or fleet size changes.
                key = json.dumps([int(seed), rover]).encode()
                rng = np.random.Generator(np.random.PCG64(
                    int.from_bytes(hashlib.sha256(key).digest()[:16], "little")))
                streams[rover] = rng, pose, np.zeros(3)
            rng, previous, error = streams[rover]
            units = sum(_motion(previous, pose))
            if units:
                error = error + rng.standard_normal(3) * math.sqrt(units) * sigma
            streams[rover] = rng, pose, error
            c, s = math.cos(error[2]), math.sin(error[2])
            out[:2, :3] = np.array([[c, -s], [s, c]]) @ pose[:2, :3]
            out[:2, 3] += error[:2]
        result.append(dict(f, T_local_camera=out))
    return result


def _track(local, truth):
    """Remove only the unknown source gauge via the first paired camera."""
    aligned = truth[0] @ np.linalg.inv(local[0]) @ local
    xy = aligned[:, :2, 3] - truth[:, :2, 3]
    rotation = aligned[:, :3, :3] @ truth[:, :3, :3].transpose(0, 2, 1)
    yaw = np.arctan2(rotation[:, 1, 0], rotation[:, 0, 0])
    distance, turn = np.array([_motion(a, b) for a, b in zip(truth, truth[1:])]).T
    return dict(poses=len(local), distance_m=distance.sum(), turn_rad=turn.sum(),
                exposure=np.cumsum(distance + turn).sum(),
                xy_sse_m2=np.sum(xy**2), yaw_sse_rad2=np.sum(yaw**2))


def calibrate(runtime):
    """Pool squared first-anchor errors over the five fixed, separate maze runs.

    E[|XY_i|²] = 2 σ_xy² U_i, E[yaw_i²] = σ_yaw² U_i for cumulative
    motion U_i. This matches pooled RMS, not the distribution of slips or
    corrections. Correlated observations are not independent replicates.
    """
    tracks = []
    hashes = {}
    for run in MAZE_RUNS:
        blobs = [(runtime/run/name).read_bytes() for name in
                 ("probe-estimator-cutoff.json", "probe-keyframe-truth.json")]
        hashes[run] = [hashlib.sha256(blob).hexdigest() for blob in blobs]
        cut, ref = map(json.loads, blobs)
        labels = ref["frames"]
        if (cut["run_id"] != run or ref["run_id"] != run or cut["manually_edited"]
                or set(cut["frames"]) != set(labels)):
            raise ValueError(f"{run}: inconsistent or edited maze data")
        for rover in ("rover_a", "rover_b"):
            ids = sorted((k for k in labels if labels[k]["robot"] == rover),
                         key=lambda k: labels[k]["stamp_ns"])
            local, truth = [], []
            for k in ids:
                source, submap, stamp, camera = cut["frames"][k]
                packet = cut["packets"][submap]
                if (packet["robot_id"] != rover or packet["source_id"] != source
                        or k not in packet["keyframe_ids"] or stamp != labels[k]["stamp_ns"]):
                    raise ValueError(f"{run}: frame provenance mismatch")
                local.append(np.asarray(packet["T_local_submap"]) @ camera)
                truth.append(labels[k]["T_world_camera"])
            data = _track(np.stack(local), np.stack(truth))
            tracks.append(dict(run=run, rover=rover, **data))
    totals = {key: sum(t[key] for t in tracks)
              for key in ("poses", "exposure", "xy_sse_m2", "yaw_sse_rad2")}
    if totals["poses"] != 552:
        raise ValueError("Unexpected calibration inventory")
    return dict(
        poses=totals["poses"],
        xy_rmse_m=math.sqrt(totals["xy_sse_m2"]/totals["poses"]),
        yaw_rmse_deg=math.degrees(math.sqrt(totals["yaw_sse_rad2"]/totals["poses"])),
        xy_sigma_m=math.sqrt(totals["xy_sse_m2"]/(2*totals["exposure"])),
        yaw_sigma_rad=math.sqrt(totals["yaw_sse_rad2"]/totals["exposure"]),
        cutoff_and_truth_sha256=hashes, tracks=tracks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", type=Path, help="Gazebo .runtime containing the five maze cutoffs")
    print(json.dumps(calibrate(parser.parse_args().runtime), indent=2, allow_nan=False))

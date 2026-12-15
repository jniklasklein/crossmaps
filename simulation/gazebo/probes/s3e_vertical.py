"""E9 sensitivity check only: fit a constant right-row offset on the first pair.

Scores use the same later stereo pairs and the same mutual SIFT features for
both variants. A smaller row residual or more depth coverage is not proof of
metric accuracy. No pose, retrieval, mapping or ground-truth inputs.
"""
import argparse
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from s3e_adapter import ROBOTS, connect, inventory, packets
from s3e_stereo import Stereo


def signed_offsets(left, right):
    sift = cv.SIFT_create(nfeatures=1200)
    a, da = sift.detectAndCompute(left, None)
    b, db = sift.detectAndCompute(right, None)
    if min(len(a), len(b)) < 2:
        return np.empty(0)

    def good(x, y):
        return {m.queryIdx: m.trainIdx for m, n in cv.BFMatcher().knnMatch(x, y, k=2)
                if m.distance < 0.7 * n.distance}

    reverse = good(db, da)
    return np.array([a[i].pt[1] - b[j].pt[1] for i, j in good(da, db).items()
                     if reverse.get(j) == i])


def shift_right_camera(camera, offset):
    """Shift the rectification map, not already sampled RGB. Keep disparity scale."""
    mx, my = cv.convertMaps(*camera.maps[1], cv.CV_32FC1)
    y, x = np.indices(my.shape, dtype=np.float32)
    shifted = [cv.remap(m, x, y - offset, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
               for m in (mx, my)]
    camera.maps[1] = cv.convertMaps(*shifted, cv.CV_16SC2)


def compare(db, agent, directory, limit, stride):
    calibration = directory / (agent.lower() + ".yaml")
    stock, shifted = Stereo(calibration), Stereo(calibration)
    images = packets(db, inventory(db, agent, limit=limit))
    _, _, a, b, _ = next(images)
    initial = signed_offsets(*stock.rectify(a, b))
    if not len(initial):
        raise ValueError(f"No initial correspondences on {agent}")
    offset = float(np.median(initial))
    shift_right_camera(shifted, offset)
    rows = []
    for i, (_, _, a, b, _) in enumerate(images, start=1):
        if i % stride:
            continue
        dy = signed_offsets(*stock.rectify(a, b))
        record = {"index": i, "matches": len(dy)}
        for label, camera, change in (("released", stock, 0), ("shifted", shifted, offset)):
            _, _, stats = camera.compute(a, b)
            stats["median_abs_y_px"] = float(np.median(abs(dy - change))) if len(dy) else None
            record[label] = stats
        rows.append(record)
    if not rows:
        raise ValueError("No held-out frames")
    summary = {}
    for label in ("released", "shifted"):
        summary[label] = {}
        for k in rows[0][label]:
            values = [r[label][k] for r in rows if r[label][k] is not None]
            summary[label][k] = float(np.median(values)) if values else None
    print(agent, offset, len(rows), summary, flush=True)
    return {"first_matches": len(initial), "offset_px": offset, "medians": summary, "rows": rows}


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("database", type=Path)
    cli.add_argument("calibration", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--limit", type=int, default=350)
    cli.add_argument("--stride", type=int, default=10)
    args = cli.parse_args()
    if args.stride <= 0 or args.limit <= args.stride:
        cli.error("Specify limit > stride > 0")
    cv.setNumThreads(2)
    with connect(args.database) as conn:
        results = {name: compare(conn, name, args.calibration, args.limit, args.stride)
                   for name in ROBOTS}
    with args.output.open("x") as f:
        json.dump({"limit": args.limit, "stride": args.stride, "agents": results}, f,
                  allow_nan=False, sort_keys=True, indent=2)
        f.write("\n")

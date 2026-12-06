"""Conservative negative evidence for a historical *instance* link.

This is a veto, not an associator. Cloud distances between partial surfaces are
not instance distances: floors, walls, slender objects and disconnected views
are deliberately outside its competence. Never use Gazebo names, poses, or
scoring labels here. Units are meters and seconds unless marked otherwise.
"""
from dataclasses import dataclass
from itertools import combinations, islice
import math

import numpy as np


@dataclass(frozen=True)
class RecentSupport:
    lower: tuple
    upper: tuple
    # Only independently witnessed intervals on the coordinator receipt clock.
    intervals: tuple


def recent_entity_support(captures, *, source_latest_ns, distinct, structural=False):
    """Summarize direct observations of one local ID in one aligned session.

    Supply up to five newest-first (fid, stamp_ns, current_world_xyz, receipt_s)
    rows, BEFORE any historical-view diversity selection. source_latest_ns is
    the latest stamp for the *source*, not the last sighting of this local ID.
    receipt_s is capture receipt on one coordinator's monotonic clock (not
    render time); different ROS clocks are never compared. distinct(fid,fid)
    must test a real viewpoint baseline, not just different frame numbers.
    Caller must withhold inferred memberships and provisional/invalid poses.
    Return None for missing, weak, elongated/planar, inconsistent or old data.
    """
    if structural or source_latest_ns is None:
        return None
    patches, seen_ids, seen_stamps = [], set(), set()
    for fid, stamp_ns, points, receipt in islice(captures, 5):
        if (fid is None or stamp_ns is None or receipt is None or not math.isfinite(receipt)
                or not 0 <= source_latest_ns - stamp_ns <= 30_000_000_000
                or fid in seen_ids or stamp_ns in seen_stamps):
            continue
        seen_ids.add(fid)
        seen_stamps.add(stamp_ns)
        cloud = np.asarray(points)
        if cloud.ndim != 2 or cloud.shape[1:] != (3,) or len(cloud) < 20:
            continue
        # Cap numerical work even if a dense caller forgot to voxel-sample.
        cloud = cloud[::max(1, math.ceil(len(cloud) / 384))]
        cloud = cloud[np.isfinite(cloud).all(axis=1)]
        if len(cloud) < 20:
            continue
        _, first = np.unique(np.floor(cloud / .04), axis=0, return_index=True)
        if len(first) < 16:
            continue  # Lots of pixels on one very small patch are not a sighting.
        cloud = cloud[first]
        lower, upper = np.quantile(cloud, [0.02, 0.98], axis=0)
        if np.linalg.norm(upper - lower) > 1.25:
            return None  # A credible large extent is affirmative *ambiguity*.
        inside = np.all((cloud >= lower) & (cloud <= upper), axis=1)
        core = cloud[inside]
        if len(core) < 12:
            continue
        # Orientation-independent: coplanar patches remain ambiguous even on
        # a diagonal wall, or if the two cameras see very distant fragments.
        rms = np.sqrt(np.maximum(0., np.linalg.eigvalsh(np.cov(core.T))))
        if rms[0] < .045 or rms[0] < .18 * rms[-1]:
            return None
        patches.append((fid, float(receipt), lower, upper, np.median(core, axis=0)))
    if len(patches) < 2:
        return None
    lower = np.min([p[2] for p in patches], axis=0)
    upper = np.max([p[3] for p in patches], axis=0)
    diameter = np.linalg.norm(upper - lower)
    if diameter > 1.25:
        return None
    intervals = []
    for a, b in combinations(patches, 2):
        if np.linalg.norm(a[4] - b[4]) > max(.12, .25 * diameter):
            return None  # Same local ID may already pool different object parts.
        start, end = sorted((a[1], b[1]))
        if .5 <= end - start <= 12. and distinct(a[0], b[0]):
            intervals.append((start, end))
    return RecentSupport(tuple(lower), tuple(upper), tuple(intervals)) if intervals else None


def direct_entity_contradiction(left, right):
    """Only two concurrent, repeatable, well-separated compact supports veto."""
    if left is None or right is None:
        return False
    if not any(min(a1, b1) - max(a0, b0) >= .5
               for a0, a1 in left.intervals for b0, b1 in right.intervals):
        return False  # Different passes might have observed an object that moved.
    lo_a, hi_a = np.asarray(left.lower), np.asarray(left.upper)
    lo_b, hi_b = np.asarray(right.lower), np.asarray(right.upper)
    gaps = np.maximum(0., np.maximum(lo_a - hi_b, lo_b - hi_a))
    diameter = max(np.linalg.norm(hi_a - lo_a), np.linalg.norm(hi_b - lo_b))
    # Separate entire bounding boxes by at least a conservative instance scale.
    # Never treat merely low bidirectional overlap as a direct contradiction.
    return bool(np.linalg.norm(gaps) > max(.75, 1.25 * diameter))

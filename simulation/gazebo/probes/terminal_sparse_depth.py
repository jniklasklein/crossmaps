"""Depth-only retrieval control for the terminal replay.

Replace only the DINO ranking in terminal_eval.jobs. The subsequent native
RGB-D pose estimator still uses visual features; it is not a depth-only SLAM
system. Each descriptor is the backend's eight float32 shape statistics.
"""
from collections import defaultdict

from alignment_pairs import geometry
from collab_backend import Backend


def jobs(frames):
    """Nominate at most two earlier views per peer, ties by opaque frame ID."""
    backend = Backend({'retrieval_mode': 'geometry'})
    banks = defaultdict(dict)
    result = []
    seen = set()
    for frame in frames:
        robot, q = frame['robot_id'], frame['id']
        if q in seen:
            raise ValueError('Duplicate capture ID')
        seen.add(q)
        # Match the live backend's registered-depth path, without RGB, poses,
        # surfaces, or a cached descriptor that could belong to another view.
        points, _ = geometry.depth_points(frame['depth'], frame['K'])
        points, _ = geometry.voxel_sample(points, limit=backend.config['keyframe_points'])
        descriptor = geometry.geometry_descriptor(points)
        if descriptor is None:
            raise ValueError(f'Insufficient depth for a budget-matched comparison: {q}')
        query = {'geometry_descriptor': descriptor}
        for peer, bank in sorted(banks.items()):
            if peer == robot:
                continue
            scores = [(-backend._scores(query, target)['geometry'], key)
                      for key, target in bank.items()]
            result.extend((q, key) for _, key in sorted(scores)[:2])
        banks[robot][q] = query
    return result

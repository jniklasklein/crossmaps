"""E11: challenge only motion-transferred scene conflicts, not direct fits.

The pose check is a two-hypothesis sensitivity test, not a learned covariance.
A complete chain of local RGB-D measurements offers a second motion estimate.
We never change the inter-agent estimate, produce a new vote, or use labels.
The independent depth guard still runs on the original proposal in the caller.
"""
import math

import numpy as np

import terminal_eval as ev
from collab_scene_context import assess as pair_check
from maze_context_depth import LIMIT as MAX_VIEWS


def displacement(a, b):
    """Bound a correction at both optical origins, not at a remote map origin."""
    m, theta = ev.geometry.pose_delta(a, b)
    reverse, _ = ev.geometry.pose_delta(np.linalg.inv(a), np.linalg.inv(b))
    return max(m, reverse), math.degrees(theta)


def agrees(distance, angle):
    return (distance <= ev.CONFIG['transform_agreement_translation']
            and angle <= ev.CONFIG['transform_agreement_rotation_deg'])


def depth_test(source, target, original, alternate):
    """Hold the *images* fixed. The chain must also explain their depth.

    These are already-observed historic views, not a new loop proposal.
    Compare visible rays in both directions; do not rescue a veto by hiding
    more points, or merely by changing which segmented patches are visible.
    """
    stride = max(2, math.ceil(math.sqrt(source['depth'].size/36000)))
    cloud, _ = ev.geometry.depth_points(source['depth'], source['K'], stride=stride)
    old = ev.geometry._visible_depth_score(cloud, original, target)
    new = ev.geometry._visible_depth_score(cloud, alternate, target)
    limit = ev.VERIFY['max_rmse']
    ok = (old['rmse'] > limit >= new['rmse'] and new['free'] <= .18
          and min(old['measured'], new['measured']) >= 40
          and new['inliers'] > old['inliers'])
    return dict(ok=bool(ok), original=old, alternate=new)


class RobustHistory(ev.MajorityHistory):
    """Single-threaded replay. Only conflicts invoke the cached local verifier."""

    def __init__(self, views):
        super().__init__(views)
        self._keys = tuple(self.views)
        self._local_fits = {}

    @property
    def local_checks(self):
        return set(self._local_fits)

    def assess(self, q, t, T_target_source):
        self._seed = q, t, T_target_source
        self._audit = []
        # Preserve the direct veto, selection, adjacency and stopping rule.
        # If one challenge succeeds, still check the other historical pairs.
        result = super().assess(q, t, T_target_source)
        return dict(result, challenges=self._audit)

    def _contradiction(self, i, j, pose):
        if not super()._contradiction(i, j, pose):
            return False
        audit = dict(pair=[i, j], local_checks=[])
        self._audit.append(audit)
        audit['reason'] = self._challenge(i, j, pose, audit)
        audit['withdrawn'] = audit['reason'] == 'motion_sensitive'
        return not audit['withdrawn']

    def _motion(self, start, end, audit):
        """Return T_end_start. Never splice in a partial path or cross a reset."""
        a, b = self.views[start], self.views[end]
        before = np.linalg.inv(b['T_local_camera']) @ a['T_local_camera']
        if start == end:
            return before, False
        lo, hi = sorted((self.order[start], self.order[end]))
        keys = [k for k in self._keys[lo:hi+1] if self.views[k]['robot_id'] == a['robot_id']]
        if (a['robot_id'] != b['robot_id'] or len(keys) > MAX_VIEWS
                or any(self.views[k]['source_id'] != a['source_id'] for k in keys)):
            return before, False
        total = np.eye(4)
        for earlier, later in zip(keys, keys[1:]):
            key = later, earlier
            audit['local_checks'].append([later, earlier])
            if key not in self._local_fits:
                fit = ev.geometry.verify_rgbd(self.views[later], self.views[earlier], **ev.VERIFY)
                self._local_fits[key] = ev.rigid(fit['T_target_source']) if fit['ok'] else None
            step = self._local_fits[key]
            if step is None:
                return before, False
            prior = (np.linalg.inv(self.views[earlier]['T_local_camera'])
                     @ self.views[later]['T_local_camera'])
            if not agrees(*displacement(prior, step)):
                return before, False
            total = total @ step
        after = total if self.order[start] > self.order[end] else np.linalg.inv(total)
        # Bound each adjacent step above and the final two-view prediction
        # below. Do not compare at a remote seed origin after a long turn.
        return after, True

    def _challenge(self, i, j, pose, audit):
        x, y = self.views[i], self.views[j]
        original = audit['original'] = pair_check(x, y, pose)
        if original['free'] <= original['appearance']:
            return 'appearance_conflict'
        q, t, seed = self._seed
        left, ok_left = self._motion(i, q, audit)
        right, ok_right = self._motion(j, t, audit)
        audit['complete'] = [ok_left, ok_right]
        if not (ok_left or ok_right):
            return 'no_complete_local_check'
        # Use the one alternative prescribed by the available motion evidence.
        # An uncovered endpoint retains its original estimated movement.
        alternate = np.linalg.inv(right) @ seed @ left
        m, deg = displacement(pose, alternate)
        audit.update(delta_m=m, delta_deg=deg)
        if not agrees(m, deg):
            return 'inconsistent_local_motion'
        test = audit['alternate'] = pair_check(x, y, alternate)
        if (test['veto'] or test['tested'] < original['tested']
                or 2 * test['conflicts'] >= test['tested']):
            return 'unresolved_scene_conflict'
        audit['depth'] = [depth_test(x, y, pose, alternate),
                          depth_test(y, x, np.linalg.inv(pose), np.linalg.inv(alternate))]
        if not all(row['ok'] for row in audit['depth']):
            return 'insufficient_depth_improvement'
        return 'motion_sensitive'

"""One-pass gyro-guided stereo visual odometry for S3E.

Local origin is the first rectified left camera of this tracking epoch, with
axes aligned to the first IMU (approximately x forward, z up). IMU
angular velocity predicts tracks and checks the visual rotation. The metric
motion itself comes from stereo PnP: no acceleration integration, map priors,
pose optimization, loop closures, inter-agent information or reference poses.
A broken track starts a new coordinate frame, never a zero-motion constraint.
"""
import cv2
import numpy as np


def _gyro(imu, start, end, R_imu_cam):
    """Integrate body angular rates (rad/s), returning current axes in old camera."""
    if len(imu) < 2:
        return None
    stamps = imu[:, 0]
    if (not np.isfinite(imu[:, :4]).all() or stamps[0] < start or stamps[-1] > end
            or np.any(np.diff(stamps) <= 0)
            or np.diff(np.r_[start, stamps, end]).max() > .035):
        return None
    # Hold the nearest available sample over each interval, including edges.
    edges = np.r_[start, stamps[:-1] + np.diff(stamps) / 2, end]
    rates = imu[:, 1:4] @ R_imu_cam
    rotation = np.eye(3)
    for delta in rates * np.diff(edges)[:, None]:
        rotation = rotation @ cv2.Rodrigues(delta)[0]
    return rotation


def _corners(gray, mask):
    """Keep local maxima in each tile, including on low-contrast ground."""
    h, w = gray.shape
    points = []
    for y in range(0, h, 128):
        for x in range(0, w, 153):
            tile = np.s_[y:y+128, x:x+153]
            pts = cv2.goodFeaturesToTrack(gray[tile], 50, .002, 8, mask=mask[tile])
            if pts is not None:
                points.append(pts + np.float32([x, y]))
    return np.vstack(points) if points else None


class Motion:
    """Independent instance per rover. Use every camera pair, not just keyframes."""

    def __init__(self, K, R_imu_cam):
        self.K = np.asarray(K, np.float64).reshape(3, 3)
        self.invK = np.linalg.inv(self.K)
        self.R_imu_cam = np.asarray(R_imu_cam, np.float64).reshape(3, 3)
        self.clahe = cv2.createCLAHE(clipLimit=3., tileGridSize=(8, 8))
        self.log_lut = np.uint8(255 * np.log1p(np.arange(256)) / np.log(256))
        self.ts = None
        self.origin = np.eye(4)
        self.origin[:3, :3] = self.R_imu_cam
        self.pose = self.origin.copy()
        self.velocity = np.zeros(3)
        self.epoch = 0

    def step(self, ts, bgr, depth_m, imu):
        """Return T_local_camera, epoch ID, diagnostics.

        Inputs: timestamp (seconds), rectified BGR uint8, aligned Z in metres
        (zero is unknown), IMU rows [t, gx, gy, gz, ax, ay, az] between exposures.
        If samples are sparse or missing, use visual tracking only and report it.
        """
        # Local contrast for sparse tracking only. Never change mapping images.
        gray = self.clahe.apply(cv2.cvtColor(cv2.LUT(bgr, self.log_lut), cv2.COLOR_BGR2GRAY))
        if not np.isfinite(ts) or gray.shape != depth_m.shape:
            raise ValueError("expected finite timestamp and aligned RGB-D")
        imu = np.asarray(imu, dtype=np.float64).reshape(-1, 7)
        diag = dict(status='start', reason='', gyro_used=False, gyro_samples=len(imu),
                    tracks=0, inliers=0, median_px=None, step_m=None, gyro_error_deg=None)
        if self.ts is not None:
            dt = float(ts - self.ts)
            if not 0 < dt <= .35 or gray.shape != self.gray.shape:
                reason, delta = 'discontinuity', None
            else:
                rotation = _gyro(imu, self.ts, ts, self.R_imu_cam)
                diag['gyro_used'] = rotation is not None
                reason, delta = self._track(gray, dt, rotation, diag)
            if delta is None:
                self.epoch += 1
                self.pose = self.origin.copy()
                self.velocity.fill(0)
                diag.update(status='reset', reason=reason)
            else:
                self.pose = self.pose @ delta
                self.velocity = delta[:3, :3].T @ delta[:3, 3] / dt
                diag.update(status='tracked')
        self.gray, self.depth, self.ts = gray, depth_m.copy(), ts
        return self.pose.copy(), self.epoch, diag

    def _track(self, gray, dt, rotation, diag):
        # Exclude tiny disparities (at ~210 px*m, 40 m is just 5 pixels).
        mask = ((self.depth > .2) & (self.depth < 40)).astype(np.uint8)
        pts = _corners(self.gray, mask)
        if pts is None or len(pts) < 12:
            return 'no_corners_with_depth', None
        pred = None
        if rotation is not None:
            # Predict in the new view with measured angular rate and the
            # previous velocity. Never accept this prediction as a pose.
            x, y = pts[:, 0].astype(int).T
            z = self.depth[y, x]
            old = np.c_[pts[:, 0], np.ones(len(pts))] @ self.invK.T * z[:, None]
            image = (old - self.velocity * dt) @ rotation @ self.K.T
            pred = (image[:, :2] / np.maximum(.1, image[:, 2:])).astype(np.float32)
            pred = pred[:, None, :].copy()
        opts = dict(winSize=(21, 21), maxLevel=2, minEigThreshold=.00001,
                    criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, .02))
        dst, good, _ = cv2.calcOpticalFlowPyrLK(
            self.gray, gray, pts, pred,
            flags=cv2.OPTFLOW_USE_INITIAL_FLOW if pred is not None else 0, **opts)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(
            gray, self.gray, dst, pts.copy(), flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **opts)
        keep = (good[:, 0] & reverse[:, 0]).astype(bool)
        keep &= np.linalg.norm((back - pts)[:, 0], axis=1) < 1.
        keep &= ((dst[:, 0] >= 0) & (dst[:, 0] < gray.shape[::-1])).all(axis=1)
        src, dst = pts[keep, 0], dst[keep, 0]
        diag['tracks'] = len(src)
        if len(src) < 12:
            return 'few_tracks', None
        x, y = src.astype(int).T
        z = self.depth[y, x]
        xyz = np.c_[src, np.ones(len(src))] @ self.invK.T * z[:, None]
        ok, rot, t, ids = cv2.solvePnPRansac(
            xyz, dst, self.K, None, iterationsCount=100, reprojectionError=2.,
            confidence=.999, flags=cv2.SOLVEPNP_AP3P)
        if not ok or ids is None:
            return 'no_pose', None
        ids = ids.ravel()
        diag['inliers'] = len(ids)
        if len(ids) < max(12, .3 * len(dst)):
            return 'few_inliers', None
        if np.any(np.ptp(dst[ids], axis=0) < .15 * np.array(gray.shape[::-1])):
            return 'localized_inliers', None
        rot, t = cv2.solvePnPRefineLM(xyz[ids], dst[ids], self.K, None, rot, t)
        R = cv2.Rodrigues(rot)[0]
        points = xyz[ids] @ R.T + t.T
        if not np.isfinite(points).all() or np.any(points[:, 2] <= 0):
            return 'invalid_projection', None
        image = points @ self.K.T
        error = np.linalg.norm(image[:, :2] / image[:, 2:] - dst[ids], axis=1)
        diag['median_px'] = float(np.median(error))
        if diag['median_px'] > 1.5:
            return 'large_residual', None
        if rotation is not None:
            mismatch = np.linalg.norm(cv2.Rodrigues(rotation @ R)[0])
            diag['gyro_error_deg'] = float(np.rad2deg(mismatch))
            if diag['gyro_error_deg'] > 5.:
                return 'gyro_disagreement', None
        distance = float(np.linalg.norm(t))
        if distance > .10 + 5. * dt or np.linalg.norm(cv2.Rodrigues(R)[0]) > .1 + 4. * dt:
            return 'implausible_step', None
        diag['step_m'] = distance
        delta = np.eye(4)
        delta[:3, :3] = R.T
        delta[:3, 3] = -R.T @ t.ravel()
        return '', delta

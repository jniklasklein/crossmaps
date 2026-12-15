"""Reconstruct metric optical-z depth from the two raw S3Ev1 colour cameras.

The released LEFT/RIGHT.P are *not* rectified projections. Their first
three columns repeat the unequal raw K and RIGHT.P's last column contains
the stereo translation in mm (not pixel metres). Use the measured stereo
extrinsics, not Camera.bf, which assumes a nominal 360 mm baseline.
"""
import cv2 as cv
import numpy as np


class Stereo:
    """Half-resolution, zero-disparity rectification; no depth hole filling."""

    def __init__(self, path_to_yaml):
        fs = cv.FileStorage(str(path_to_yaml), cv.FILE_STORAGE_READ)
        try:
            if not fs.isOpened():
                raise ValueError(f"Cannot load {path_to_yaml}")
            K, D, K2, D2, R, P, Tic = (
                fs.getNode(key).mat() for key in
                ("LEFT.K", "LEFT.D", "RIGHT.K", "RIGHT.D", "RIGHT.R", "RIGHT.P", "Tic")
            )
            self.raw_size = tuple(int(fs.getNode("LEFT." + k).real()) for k in ("width", "height"))
        finally:
            fs.release()
        if any(m is None for m in (K, D, K2, D2, R, P, Tic)):
            raise ValueError("Missing S3Ev1 stereo calibration")
        T = P[:, 3] * 1e-3
        self.baseline_m = float(np.linalg.norm(T))
        if (not np.allclose(P[:, :3], K2) or not -0.40 < T[0] < -0.32
                or not np.isclose(np.linalg.det(R), 1.0, atol=1e-4)):
            raise ValueError("Expected S3Ev1 raw extrinsics in mm")
        self.size = tuple(n // 2 for n in self.raw_size)
        a, b, pl, pr, *_ = cv.stereoRectify(
            K, D, K2, D2, self.raw_size, R, T, flags=cv.CALIB_ZERO_DISPARITY,
            alpha=0, newImageSize=self.size,
        )
        self.K = pl[:, :3].copy()
        self.bf = float(-pr[0, 3])
        self.R_imu_cam = Tic[:3, :3] @ a.T
        self.t_imu_cam = Tic[:3, 3].copy()
        self.maps = [cv.initUndistortRectifyMap(k, d, r, self.K, self.size, cv.CV_16SC2)
                     for k, d, r in ((K, D, a), (K2, D2, b))]
        self.disparities = 128
        self.matcher = cv.StereoSGBM_create(
            minDisparity=0, numDisparities=self.disparities, blockSize=5,
            P1=8*25, P2=32*25, preFilterCap=31, uniquenessRatio=10,
            speckleWindowSize=60, speckleRange=2, disp12MaxDiff=1,
            mode=cv.STEREO_SGBM_MODE_SGBM_3WAY,
        )

    def rectify(self, left_bgr, right_bgr):
        """Return left, right BGR arrays in the rectified camera model."""
        for im in (left_bgr, right_bgr):
            if im.shape != (*self.raw_size[::-1], 3) or im.dtype != np.uint8:
                raise ValueError("Expected a calibrated-size S3E uint8 BGR image")
        return tuple(cv.remap(im, *maps, interpolation=cv.INTER_LINEAR)
                     for im, maps in zip((left_bgr, right_bgr), self.maps))

    def _disparity(self, a, b):
        # OpenCV skips the first numDisparities columns even for distant
        # objects. Pad the search and explicitly reject out-of-image matches.
        n = self.disparities
        raw = self.matcher.compute(*(cv.copyMakeBorder(im, 0, 0, n, 0, cv.BORDER_REPLICATE)
                                     for im in (a, b)))
        return raw[:, n:].astype(np.float32) / 16

    def compute(self, left_bgr, right_bgr):
        left, right = self.rectify(left_bgr, right_bgr)
        a, b = (cv.cvtColor(im, cv.COLOR_BGR2GRAY) for im in (left, right))
        dl = self._disparity(a, b)
        dr = cv.flip(self._disparity(cv.flip(b, 1), cv.flip(a, 1)), 1)
        depth, stats = consistent_depth(dl, dr, self.bf)
        return left, depth, stats

    def epipolar_error(self, left_bgr, right_bgr):
        """Check vertical residual independently of the scan-line matcher.

        Mutual 0.7-ratio SIFT correspondences on the rectified colour pair.
        No geometric prefilter: outliers contribute to the residual. This
        is an image consistency diagnostic, not metric depth ground truth.
        """
        sift = cv.SIFT_create(nfeatures=1200)
        (a, da), (b, db) = [sift.detectAndCompute(im, None)
                            for im in self.rectify(left_bgr, right_bgr)]
        if len(a) < 2 or len(b) < 2:
            return {"matches": 0, "median_abs_y_px": None, "p90_abs_y_px": None}

        def good(x, y):
            return {m.queryIdx: m.trainIdx for m, n in cv.BFMatcher().knnMatch(x, y, k=2)
                    if m.distance < 0.7 * n.distance}

        reverse = good(db, da)
        dy = [abs(a[i].pt[1] - b[j].pt[1]) for i, j in good(da, db).items()
              if reverse.get(j) == i]
        return {
            "matches": len(dy),
            "median_abs_y_px": float(np.median(dy)) if dy else None,
            "p90_abs_y_px": float(np.percentile(dy, 90)) if dy else None,
        }


def consistent_depth(dl, dr, bf):
    """Require positive disparities in both directions within one pixel."""
    h, w = dl.shape
    right_x = np.arange(w, dtype=np.float32) - dl
    x = np.clip(np.rint(right_x).astype(np.int32), 0, w - 1)
    reverse = dr[np.arange(h)[:, None], x]
    valid = (dl > 0) & (right_x >= 0) & (reverse > 0) & (np.abs(dl - reverse) <= 1)
    depth = np.divide(bf, dl, out=np.zeros_like(dl), where=valid)
    return depth, {
        "positive_frac": float(np.mean(dl > 0)),
        "consistent_frac": float(np.mean(valid)),
        "within_8m_frac": float(np.mean(valid & (depth <= 8))),
        "within_5m_frac": float(np.mean(valid & (depth <= 5))),
    }

"""Positive, bidirectional RGB-D evidence for a *requested* view pair.

The pose is a prediction, not estimated or refined on these pixels. Never
consult other exposures, poses, learned descriptors or the fit grid. A pass
is evidence for the prediction, not a way to distinguish identical rooms.
"""
import numpy as np


ROWS, COLS, SIDE = 6, 8, 5
N = ROWS * COLS * SIDE**2
NEIGHBORS = np.array([[0, 0], [0, -2], [0, 2], [-2, 0], [2, 0]])


def _stable(depth, u, v):
    """Only score measured interiors; depth holes and silhouettes abstain."""
    z = depth[v[:, None] + NEIGHBORS[:, 1], u[:, None] + NEIGHBORS[:, 0]]
    lo, hi = z.min(axis=1), z.max(axis=1)
    with np.errstate(invalid='ignore'):  # inf - inf: outside measured range
        return (lo >= .20) & (hi <= 8.) & (hi - lo <= .06 + .012 * lo)


def _prepare(frame):
    depth, rgb, k = frame['depth'], frame['rgb'], frame['K']
    h, w = depth.shape
    if h < ROWS*SIDE+4 or w < COLS*SIDE+4:
        raise ValueError('Insufficient resolution for independent witness samples')
    # Equal weight per tile, even across cameras of different resolutions.
    y, x = np.indices((ROWS*SIDE, COLS*SIDE)).reshape(2, -1)
    tile = (y//SIDE)*COLS + x//SIDE
    u = 2 + ((x+.5)*(w-4)/(COLS*SIDE)).astype(int)
    v = 2 + ((y+.5)*(h-4)/(ROWS*SIDE)).astype(int)
    use = _stable(depth, u, v)
    u, v = u[use], v[use]
    points = np.column_stack(((u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1],
                              np.ones(len(u)))) * depth[v, u, None]
    return points, rgb[v, u].astype(np.int16), tile[use]


def _compare(samples, target, transform):
    points, color, tile = samples
    depth, k = target['depth'], target['K']
    h, w = depth.shape
    p = points @ transform[:3, :3].T + transform[:3, 3]
    z = p[:, 2]
    u, v = np.rint(p[:, :2]*[k[0, 0], k[1, 1]]/np.maximum(z[:, None], .2)
                   + k[:2, 2]).astype(int).T
    inside = (u >= 2) & (v >= 2) & (u < w-2) & (v < h-2) & (z >= .2) & (z <= 8.)
    u, v = u.clip(2, w-3), v.clip(2, h-3)
    dz = depth[v, u] - z
    tol = .06 + .012*z
    # Negative residual: nearer surface hides the predicted point. Positive
    # residual: the predicted point lies in measured free space, a conflict.
    observed = inside & _stable(depth, u, v) & (dz >= -tol)
    delta = np.abs(color - target['rgb'][v, u]).max(axis=1)
    support = observed & (dz <= tol) & (delta <= 32)

    def counts(mask):
        return np.bincount(tile[mask], minlength=ROWS*COLS)

    total, good = counts(observed), counts(support)
    # An entire contradictory region cannot hide behind an agreeing floor.
    conflict = (total >= 10) & (2*good <= total)
    populated = (good >= 10) & (good >= .8*total)
    # Measure colour variation only among agreeing rays (RMS over channels).
    labels = tile[support]
    variance = np.zeros(ROWS*COLS)
    for channel in color[support].astype(float).T:
        first = np.bincount(labels, channel, minlength=len(variance))
        second = np.bincount(labels, channel**2, minlength=len(variance))
        variance += second*good - first**2
    textured = populated & (variance >= 3*(12*good)**2)
    rows, cols = np.nonzero(textured.reshape(ROWS, COLS))
    spread = len(cols) >= 4 and cols.min() < 2 and cols.max() >= COLS-2 and np.ptp(rows) >= 2
    ok = (good.sum() >= .25*N and good.sum() >= .85*total.sum()
          and populated.sum() >= 12 and spread and not conflict.any())
    return dict(ok=bool(ok), observed=int(total.sum()), agreeing=int(good.sum()),
                supported_tiles=int(populated.sum()), textured_tiles=len(cols),
                spread=bool(spread), conflicting_tiles=int(conflict.sum()))


class Witness:
    """Only back-project a view when a request for it has actually arrived."""
    def __init__(self, frames):
        self.frames = frames
        self.samples = {}

    def _samples(self, i):
        if i not in self.samples:
            self.samples[i] = _prepare(self.frames[i])
        return self.samples[i]

    def measure(self, q, t, T_target_source):
        pose = np.asarray(T_target_source, dtype=float)
        if q == t or pose.shape != (4, 4) or not np.isfinite(pose).all():
            raise ValueError('Expected distinct views and a finite camera transform')
        a = _compare(self._samples(q), self.frames[t], pose)
        b = _compare(self._samples(t), self.frames[q], np.linalg.inv(pose))
        return dict(ok=a['ok'] and b['ok'], forward=a, reverse=b)

    def assess(self, q, t, T_target_source):
        return self.measure(q, t, T_target_source)['ok']

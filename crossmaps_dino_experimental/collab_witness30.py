"""Pair-local E30 witness. A repeated plane is not a negative observation.

Only registered RGB, metric depth and intrinsics from two paid images are
needed. Distinguish evidence *against* the fit from too little 3-D structure.
"""
import numpy as np


def _sample(a, b, T):
    """Uniform angular samples; discard silhouettes and occluded projections."""
    h, w = a['depth'].shape
    step = max(1, round(max(w, h) / 96))
    v, u = np.mgrid[step//2:h:step, step//2:w:step].reshape(2, -1)
    z = a['depth'][v, u]
    keep = (z > .12) & (z <= 12.)
    v, u, z = v[keep], u[keep], z[keep]
    k = a['K']
    xyz = np.column_stack(((u-k[0,2])*z/k[0,0], (v-k[1,2])*z/k[1,1], z))
    q = xyz @ T[:3,:3].T + T[:3,3]
    uvz = q @ b['K'].T
    x, y = np.rint(uvz[:,:2] / np.maximum(.12, q[:,2:])).astype(int).T
    hb, wb = b['depth'].shape
    keep = ((q[:,2] > .12) & (q[:,2] <= 12.) & (x >= 2) & (x < wb-2)
            & (y >= 2) & (y < hb-2))
    x, y, d = x[keep], y[keep], q[keep,2]
    near = b['depth'][y[:,None]+[0,-2,2,0,0], x[:,None]+[0,0,0,-2,2]]
    good = np.all(np.abs(near - d[:,None]) < (.05+.012*d[:,None]), axis=1)
    return (xyz[keep][good], a['rgb'][v[keep],u[keep]][good], b['rgb'][y,x][good])


def _planar_fraction(points):
    """Deterministic two-plane consensus on an area-uniform subsample."""
    points = points[::max(1, len(points)//512)]
    n = len(points)
    rng = np.random.default_rng(42)
    for _ in range(2):
        if len(points) < 3:
            break
        x,y,z = points[rng.integers(len(points),size=(3,64))]
        normals = np.cross(y-x,z-x)
        length = np.linalg.norm(normals,axis=1)
        normals /= np.maximum(length[:,None],1.e-10)
        error = np.abs(points @ normals.T - np.sum(x*normals,axis=1))
        matches = (error < .035) & (length > .015)
        mask = matches[:,matches.sum(axis=0).argmax()]
        points = points[~mask]
    return 1.-len(points)/n


def _pattern(a,b,T,points):
    """Test registered two-tone detail, allowing for a small residual shift."""
    if len(points) < 4:
        return False
    # Search a single dense residual cluster, never an isolated pixel.
    center = np.median(points,axis=0)
    if (np.linalg.norm(points-center,axis=1) < .6).sum() < 4:
        return False
    k = a['K']
    h,w = a['depth'].shape
    i,j = np.rint((k @ center)[:2]/center[2]).astype(int)
    step = max(1, round(max(w,h)/480))
    v,u = np.mgrid[max(0,j-32*step):min(h,j+32*step):step,
                   max(0,i-32*step):min(w,i+32*step):step].reshape(2,-1)
    z = a['depth'][v,u]
    keep = (abs(z-center[2]) < .06)
    z,v,u = z[keep],v[keep],u[keep]
    xyz = np.column_stack(((u-k[0,2])*z/k[0,0],(v-k[1,2])*z/k[1,1],z))
    q = xyz @ T[:3,:3].T + T[:3,3]
    x,y = np.rint((q @ b['K'].T)[:,:2]/np.maximum(.12,q[:,2:])).astype(int).T
    hh,ww = b['depth'].shape
    step = max(1, round(max(ww,hh)/480))
    margin = 2*step
    keep = ((x>=margin)&(x<ww-margin)&(y>=margin)&(y<hh-margin)&(q[:,2]>.12))
    x,y,v,u,p,d = x[keep],y[keep],v[keep],u[keep],xyz[keep],q[keep,2]
    if len(x)<256 or np.linalg.norm(np.ptp(p,axis=0)) < .4:
        return False
    x0 = a['rgb'][v,u].mean(axis=1)
    dy,dx = np.mgrid[-2:3,-2:3].reshape(2,-1)*step
    iy,ix = y[:,None]+dy,x[:,None]+dx
    valid = (abs(b['depth'][iy,ix]-d[:,None]) < .08).all(axis=1)
    if valid.sum()<256:
        return False
    y0 = b['rgb'][iy[valid],ix[valid]].mean(axis=2)
    x0 = x0[valid,None]
    lx,hx = np.percentile(x0,[10,95])
    ly,hy = np.percentile(y0[:,12],[10,95])
    if hx-lx<70 or hy-ly<70 or hx<3*lx or hy<3*ly:
        return False
    a1,a2 = x0<lx+.25*(hx-lx),x0>lx+.75*(hx-lx)
    b1,b2 = y0<ly+.25*(hy-ly),y0>ly+.75*(hy-ly)
    return bool(min((a1 & b2).mean(axis=0).min(), (a2 & b1).mean(axis=0).min())>.02)


def _witness(a, b, T):
    p, x, y = _sample(a, b, T)
    n = len(p)
    if n < 128:
        return n, 0, 0., 0., False
    planar = _planar_fraction(p)
    luma = np.log(x.mean(1)+8) - np.log(y.mean(1)+8)
    changed = np.abs(luma - np.median(luma)) > 1.
    pattern = _pattern(a,b,T,p[changed])
    # Log-chroma cancels scalar exposure. Remove a common white balance
    # shift and require a second, spatially broad set of contrary readings.
    good = ((np.minimum(x.max(1),y.max(1)) > 32)
            & (np.maximum(x.max(1),y.max(1)) < 253))
    x, y, p = x[good], y[good], p[good]
    if len(p) < 128:
        return n, 0, 0., planar, pattern
    d = np.log(np.maximum(x, 8).astype(float)) - np.log(np.maximum(y, 8).astype(float))
    d -= d.mean(1,keepdims=True)
    d -= np.median(d,axis=0)
    far = np.linalg.norm(d,axis=1) > .55
    if far.sum() < max(24,.04*n):
        return n, int(far.sum()), 0., planar, pattern
    # A shift must be coherent in chroma, not random boundary misalignments.
    center = np.median(d[far],axis=0)
    aligned = far & (np.linalg.norm(d-center,axis=1) < .22)
    count = int(aligned.sum())
    if count < max(24,.04*n):
        return n, count, 0., planar, pattern
    pts = p[aligned]
    spread = np.linalg.norm(np.percentile(pts,95,axis=0)-np.percentile(pts,5,axis=0))
    return n, count, float(spread), planar, pattern


def assess(query, target, T):
    """Return a symmetric decision. 'ambiguous' means defer, not disprove."""
    T = np.asarray(T, float)
    left = _witness(query, target, T)
    right = _witness(target, query, np.linalg.inv(T))
    span = min(left[2],right[2])
    planar = min(left[3],right[3])
    patterns = int(left[4])+int(right[4])
    veto = span >= .9 or patterns == 2
    ambiguous = not veto and (planar >= .92 or patterns == 1)
    reason = ('chroma_conflict' if span >= .9 else 'pattern_conflict' if patterns == 2
              else 'unilateral_pattern' if patterns == 1 else 'planar_only' if ambiguous
              else 'sparse' if min(left[0],right[0]) < 128 else 'no_conflict')
    return dict(veto=veto, ambiguous=ambiguous, reason=reason, patterns=patterns,
                samples=[left[0],right[0]], conflicts=[left[1],right[1]],
                span_m=round(span,3), planar_fraction=round(planar,3))

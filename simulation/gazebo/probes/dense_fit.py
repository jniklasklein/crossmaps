"""Bounded multiscale registration of measured surfaces. No label inputs."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation


def transform(x, T):
    return x @ T[:3,:3].T + T[:3,3]


def points(frame, stride=5, far=6.):
    """Interior measured RGB-D pixels, not inpainted holes."""
    d = frame['depth']
    k = frame['K']
    v,u = np.mgrid[1:d.shape[0]-1:stride,1:d.shape[1]-1:stride]
    z = d[v,u]
    ok = np.isfinite(z) & (z>.3) & (z<far)
    for x,y in [(1,0),(-1,0),(0,1),(0,-1)]:
        ok &= np.abs(d[v+y,u+x]-z)<.05+.025*z
    return (np.c_[u[ok],v[ok],np.ones(ok.sum())]@np.linalg.inv(k).T)*z[ok,None]


def sample(points, size, limit=24000):
    if not len(points):
        return points
    indices = np.ascontiguousarray(np.floor(points/size),dtype='<i4')
    _,i = np.unique(indices.view('V12').ravel(),return_index=True)
    if len(i)>limit:
        i = i[np.random.default_rng(42).choice(len(i),limit,replace=False)]
    return points[i]


def normals(tree):
    """PCA normals and local planarity; no orientation assumption."""
    d,i = tree.query(tree.data,k=12)
    delta = tree.data[i]
    delta -= delta.mean(axis=1,keepdims=True)
    w,v = np.linalg.eigh(delta.transpose(0,2,1)@delta)
    keep = (w[:,0]<.3*w[:,1]) & (w[:,1]>.04*w[:,2])
    return v[:,:,0],keep


def increment(change):
    T = np.eye(4)
    T[:3,:3] = Rotation.from_rotvec(change[:3]).as_matrix()
    T[:3,3] = change[3:]
    return T


def update(source, tree, n, valid, T, radius):
    p = transform(source,T)
    d,idx = tree.query(p,distance_upper_bound=radius)
    i = np.flatnonzero(np.isfinite(d))
    i = i[valid[idx[i]]]
    if len(i)<80:
        return None
    # Limit support from many source points collapsing onto a single target.
    freq = np.bincount(idx[i])
    u = n[idx[i]]
    target = tree.data[idx[i]]
    delta = p[i]-target
    error = (delta*u).sum(axis=1)
    J = np.column_stack((np.cross(p[i],u),u))
    # Cauchy loss, inverse-density normal balancing to avoid domination by ground.
    W = u.T@u/len(u)+.04*np.eye(3)
    balance = np.sqrt((u*(u@np.linalg.inv(W))).sum(axis=1))
    w = balance/((1+(error/(radius*.3))**2)*freq[idx[i]])
    lhs = (J.T*w)@J
    rhs = -(J.T*w)@error
    spectrum = np.linalg.eigvalsh(lhs[3:,3:])
    ratio = float(spectrum[0]/spectrum[-1])
    if ratio<.002:
        return None
    direction = np.linalg.solve(lhs+np.eye(6)*1e-5,rhs)
    direction /= max(1.,np.linalg.norm(direction[:3])/.04,np.linalg.norm(direction[3:])/.1)
    return direction,dict(inliers=len(i),conditioning=ratio)


def quality(x,y,T,radius):
    q = transform(x,T)
    d = cKDTree(y).query(q,distance_upper_bound=radius)[0]
    return float(np.mean(1.-np.minimum(d/radius,1.)**2))


def symmetric(x,y,T,radius):
    return .5*(quality(x,y,T,radius)+quality(y,x,np.linalg.inv(T),radius))


INDOOR = ((.06,.12,6),(.025,.055,6))
STREET = ((.16,.4,10),(.08,.2,8),(.045,.1,6))


def refine(x,y,seed,levels=STREET):
    """Report proposal and held-back sample score separately from acceptance."""
    T = seed.copy()
    # Reserve one in five samples for a check outside the optimizer.
    train,test = [],[]
    for cloud in (x,y):
        if not np.isfinite(cloud).all():
            raise ValueError('Nonfinite point')
        held = np.arange(len(cloud))%5==0
        train.append(cloud[~held])
        test.append(sample(cloud[held],levels[-1][0],6000))
    if min(map(len,test))<60:
        return dict(ok=False,reason='sparse',T=seed)
    for size,radius,count in levels:
        src,tgt = (sample(z,size) for z in train)
        if min(len(src),len(tgt))<80:
            return dict(ok=False,reason='sparse',T=seed)
        tree = cKDTree(tgt)
        n,mask = normals(tree)
        for _ in range(count):
            result = update(src,tree,n,mask,T,radius)
            if result is None:
                return dict(ok=False,reason='underconstrained',T=seed)
            step,stats = result
            T = increment(step)@T
            if np.linalg.norm(step)<.0002:
                break
    before,after = [symmetric(*test,pose,levels[-1][1]) for pose in (seed,T)]
    delta = T@np.linalg.inv(seed)
    turn = np.rad2deg(Rotation.from_matrix(delta[:3,:3]).magnitude())
    shift = max(np.linalg.norm(delta[:3,3]),np.linalg.norm(T[:3,3]-seed[:3,3]))
    ok = shift<=levels[0][1] and turn<=5 and after>=before and after>=.1
    return dict(ok=bool(ok),reason='supported' if ok else 'unsupported',T=T,shift=shift,
                angle=turn,before=before,after=after,**stats)

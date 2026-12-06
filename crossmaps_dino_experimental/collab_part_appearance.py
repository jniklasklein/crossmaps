"""Capture-local descriptors over actual measured part pixels (no model or ROS).

Never pool source memory, neighbors or unobserved masks as a substitute.
Compatible with the retrospective production-DINO letterbox/patch evaluator.
"""
import numpy as np
from collab_geometry import voxel_sample


CAPTURE_DINO_VERSION = 'measured_unique_tokens_v1'
MAX_CAPTURE_DINO_DIM = 1536
MAX_CAPTURE_DINO_SURFACES = 64  # 192 KiB/frame worst-case, 48 KiB with ViT-S.


def descriptor(value):
    if value is None:
        return None
    try:
        a=np.asarray(value)
        if a.ndim!=1 or not 0<len(a)<=MAX_CAPTURE_DINO_DIM or a.dtype.kind!='f':
            return None
        a=a.astype(np.float32,copy=False)
        norm=float(np.linalg.norm(a))
        return a/norm if np.isfinite(norm) and norm>1e-8 else None
    except (TypeError,ValueError,OverflowError):
        return None


def retained_support(points):
    return voxel_sample(points,size=.04,limit=180)[0]


def capture_dino(dense, points, intrinsic):
    """Pool each occupied token once. Points are the retained optical-frame xyz."""
    if not isinstance(dense,dict):
        return None
    try:
        grid=np.asarray(dense['features']); meta=dense['meta']
        if grid.ndim!=3 or not 0<grid.shape[2]<=MAX_CAPTURE_DINO_DIM or grid.dtype.kind!='f':
            return None
        nums=np.array([meta[k] for k in ('orig_w','orig_h','scale_x','scale_y','offset_x','offset_y','patch_size')],
                      dtype=float)
        if not np.isfinite(nums).all() or np.any(nums[:4]<=0) or nums[-1]<=0:
            return None
        k=np.asarray(intrinsic); p=np.asarray(points)
        if p.ndim!=2 or p.shape[1]!=3 or k.shape!=(3,3) or not np.isfinite(k).all():
            return None
        p=p[np.isfinite(p).all(1)&(p[:,2]>0)]
        uv=(p@k.T)[:,:2]/p[:,2:]
        uv=uv[((uv>=0)&(uv<nums[:2])).all(1)]
        xy=np.floor((uv*nums[2:4]+nums[4:6])/nums[-1])
        xy=xy[((xy>=0)&(xy<[grid.shape[1],grid.shape[0]])).all(1)].astype(int)
        if not len(xy):return None
        flat=np.unique(xy[:,1]*grid.shape[1]+xy[:,0])
        # Production encoder already L2-normalizes each dense token, so do not
        # alter its weighting. Sum in float32, even if grid uses half precision.
        tokens=grid.reshape(-1,grid.shape[2])[flat]
        return descriptor(tokens.mean(axis=0,dtype=np.float32))
    except (KeyError,TypeError,ValueError,OverflowError):
        return None


def attach_capture_dino(surfaces, dense, intrinsic):
    """Annotate freshly built outgoing surface dicts only (never model memory)."""
    if dense is None:return
    ranked=sorted(surfaces[:256],key=lambda s:(-s['quality'],str(s['local_id'])))
    count=0
    for s in ranked:
        if count>=MAX_CAPTURE_DINO_SURFACES or s['quality']<.3:break
        p=retained_support(s['points_camera'])
        if len(p)<3:continue
        d=capture_dino(dense,p,intrinsic)
        if d is not None:
            s['capture_dino']=d
            count+=1

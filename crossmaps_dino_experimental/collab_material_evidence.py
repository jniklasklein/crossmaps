"""Experimental veto on a verified two-camera fit, never an identity vote.
Compare relative material colors at the *same* depth-supported surfaces.
Positive conflict requires two spatially distributed groups that cannot both
be explained by one change in camera white balance. Unknown does not veto.
"""
import numpy as np


def tile_offsets(a,b,T):
    # Same per-tile depth and log-chromaticity measurements as the original
    # offline appearance_audit control. Differently colored lights, large
    # moving objects and material changes can also create disagreement.
    cols,rows=8,6
    h, w = a['depth'].shape
    H, W = b['depth'].shape
    # Equal support per image region at different acquisition resolutions.
    y, x = np.meshgrid(np.arange(h//144, h, max(1,h//72)),
                       np.arange(w//192, w, max(1,w//96)), indexing='ij')
    x, y = x.ravel(), y.ravel()
    z = a['depth'][y,x]
    ok = np.isfinite(z) & (z > .12) & (z <= 12.)
    x, y, z = x[ok], y[ok], z[ok]
    k, l = a['K'], b['K']
    p = np.column_stack(((x-k[0,2])*z/k[0,0], (y-k[1,2])*z/k[1,1], z))
    p = p @ T[:3,:3].T + T[:3,3]
    ok = p[:,2] > .12
    p, x, y = p[ok], x[ok], y[ok]
    u = np.rint(l[0,0]*p[:,0]/p[:,2] + l[0,2]).astype(int)
    v = np.rint(l[1,1]*p[:,1]/p[:,2] + l[1,2]).astype(int)
    ok = (u>=0) & (u<W) & (v>=0) & (v<H)
    x,y,u,v,p = x[ok],y[ok],u[ok],v[ok],p[ok]
    observed = b['depth'][v,u]
    # Both nearer occluders and missing/inconsistent surfaces are unknown
    # for colour testing; a mismatch in depth alone never becomes a veto.
    ok = (np.isfinite(observed) & (observed>.12) & (observed<=12.)
          & (np.abs(observed-p[:,2]) <= .08
             + .025*p[:,2]))
    x,y,u,v = x[ok],y[ok],u[ok],v[ok]
    a_rgb = a['rgb'][y,x]; b_rgb = b['rgb'][v,u]  # persisted OpenCV BGR
    ok = ((a_rgb.max(axis=1)>24) & (a_rgb.max(axis=1)<251)
          & (b_rgb.max(axis=1)>24) & (b_rgb.max(axis=1)<251))
    def chroma(rgb):
        color = np.log(np.maximum(rgb[ok].astype(np.float32),4.))
        return color[:,[2,0]] - color[:,1:2]
    delta = chroma(a_rgb)-chroma(b_rgb)
    cell = (y[ok]*rows//h)*cols + x[ok]*cols//w
    return [(i,np.median(v,axis=0)) for i in range(rows*cols) if len(v:=delta[cell==i])>=12]


def two_materials(offsets):
    if len(offsets)<12:return False
    cells=np.array([i for i,_ in offsets]); colors=np.array([v for _,v in offsets])
    d=np.linalg.norm(colors[:,None]-colors[None,:],axis=-1)
    # Each tile already has a robust depth-conditioned median. Two groups must
    # disagree beyond both uncertainty balls, on multiple rows and columns each.
    modes=[]
    for i in range(len(cells)):
        support=cells[d[i]<=.14]
        if len(support)>=5 and len(set(support%8))>=2 and len(set(support//8))>=2:
            modes.append(i)
    return any(d[i,j]>.48 for i in modes for j in modes)


def contradiction(a,b,relative):
    return all(two_materials(tile_offsets(s,t,T))
               for s,t,T in ((b,a,relative),(a,b,np.linalg.inv(relative))))

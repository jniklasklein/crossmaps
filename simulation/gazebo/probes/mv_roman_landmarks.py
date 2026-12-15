"""Camera-only structural landmarks from short RGB-D submaps, E13."""
import numpy as np
import cv2


def cloud(frame, stride=2):
    K = frame['K']
    T = frame['T_local_camera']
    depth = frame['depth']
    z = depth[::stride,::stride]
    y,x = np.nonzero((z>.3)&(z<6))
    p = (np.c_[stride*x,stride*y,np.ones(len(x))]@np.linalg.inv(K).T)*z[y,x,None]
    xyz = p@T[:3,:3].T
    return xyz,frame['rgb'][stride*y,stride*x],p[:,2]


def detect(frame):
    """Gravity-aligned vertical street furniture. Connected occupancy, not labels."""
    xyz,color,depth = cloud(frame)
    ok = ((xyz[:,2]>-.16)&(xyz[:,2]<1.5)&(np.abs(xyz[:,:2]).max(1)<9.5))
    xyz,color,depth = xyz[ok],color[ok],depth[ok]
    ctr = frame['T_local_camera'][:3,3]
    x,y = np.rint(xyz[:,:2]*25).astype(int).T+240
    grid = np.zeros((480,480),np.uint16)
    np.add.at(grid,(x,y),1)
    mask = cv2.dilate((grid>=3).astype(np.uint8),np.ones((3,3),np.uint8))
    count,labels,stats,_ = cv2.connectedComponentsWithStats(mask)
    candidates = []
    for i,(_,_,h,w,area) in enumerate(stats):
        if i==0 or max(h,w)>20 or area<9:
            continue
        take = labels[x,y]==i
        points = xyz[take]
        if len(points)<40:
            continue
        lo,hi = np.percentile(points[:,2],[5,95])
        if lo>.24 or hi-lo<.55:
            continue
        cxy = np.median(points[:,:2],axis=0)
        radial = cxy/np.linalg.norm(cxy)
        perp = np.array([radial[1],-radial[0]])
        offsets = points[:,:2]@perp
        min_x,max_x=np.percentile(offsets,[2,98])
        width = max_x-min_x
        along = np.median(points[:,:2]@radial)+width*.38
        side = (min_x+max_x)/2
        xy = ctr[:2]+along*radial+side*perp
        rgb = np.median(color[take],axis=0)
        candidates.append((xy,width,hi-lo,len(points),rgb))
    return candidates

def clusters(frames):
    """Track isolated objects from multiple exposures within a single local odometry frame."""
    candidates = []
    for i,frame in enumerate(frames):
        for xy,width,height,count,rgb in detect(frame):
            choices = [(np.linalg.norm(xy-np.mean([x[1] for x in group],axis=0)),j)
                       for j,group in enumerate(candidates) if 0<i-group[-1][0]<=4]
            distance,idx = min(choices,default=(1.,None))
            row = (i,xy,width,height,count,rgb)
            if distance<.45:
                candidates[idx].append(row)
            else:
                candidates.append([row])
    output = []
    for group in candidates:
        if len(group)<2:
            continue
        indices,centers,widths,heights,support,colors = map(np.array,zip(*group))
        origins = np.stack([frames[i]['T_local_camera'][:3,3] for i in indices])
        if np.max(np.linalg.norm(origins[:,None]-origins[None,:],axis=2))<.12:
            continue
        if max(heights)<.9:
            continue
        output.append(dict(xy=np.median(centers,axis=0), width=np.median(widths),
                           height=max(heights),color=np.median(colors,axis=0),
                           ids=indices,cloud=centers))
    return output


def rotation(yaw):
    c,s = np.cos(yaw),np.sin(yaw)
    return np.array([[c,-s],[s,c]])


def fit(a,b):
    if len(a)<2:
        raise ValueError('Insufficient object pairs')
    A,B = a.mean(0),b.mean(0)
    x,y = a-A,b-B
    yaw = np.arctan2(np.sum(x[:,0]*y[:,1]-x[:,1]*y[:,0]),np.sum(x*y))
    R = rotation(yaw)
    return R,B-R@A


def hypotheses(first,second):
    """Robust local-frame 2D fit. One-to-one physical landmarks, not independent samples."""
    if min(len(first),len(second))<3:
        return []
    a,b = [np.array([x['xy'] for x in group]) for group in (first,second)]
    width,height = [np.abs(np.array([x[k] for x in first])[:,None]
                        -np.array([x[k] for x in second])[None,:]) for k in ('width','height')]
    compatible = (width<.22)&(height<.45)
    quality = np.exp(-((width/.2)**2+(height/.45)**2)/2)
    separation = lambda x:np.linalg.norm(x[:,None]-x[None,:],axis=2)
    dist_a,dist_b = separation(a),separation(b)
    hypotheses = {}
    for i,j in zip(*np.where(compatible)):
        for k,l in zip(*np.where(compatible & (dist_a[i,:,None]>3) &
                        (np.abs(dist_a[i,:,None]-dist_b[j,None,:])<.6))):
            if k<=i:
                continue
            x,y = [i,k],[j,l]
            for radius in (.65,.45,.35):
                R,t = fit(a[x],b[y])
                residual = np.linalg.norm((a@R.T+t)[:,None]-b[None,:],axis=2)
                residual[~compatible] = np.inf
                idx = residual.argmin(1)
                x = np.where((residual.min(1)<=radius)&
                             (residual.argmin(0)[idx]==np.arange(len(a))))[0]
                y = idx[x]
                if len(x)<3:
                    break
            if len(x)<3:
                continue
            R,t = fit(a[x],b[y])
            residual = np.linalg.norm((a[x]@R.T+t)-b[y],axis=1)
            key = tuple(zip(x,y))
            score = np.sum(quality[x,y]*np.exp(-.5*(residual/.25)**2))
            hypotheses[key] = dict(pairs=key,score=score,R=R,t=t,residual=residual)
    return sorted(hypotheses.values(),key=lambda h:-h['score'])

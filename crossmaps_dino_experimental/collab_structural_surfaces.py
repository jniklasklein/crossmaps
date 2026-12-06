"""Nonbinding shared wall/floor identities from measured, gravity-aligned RGB-D.

Coordinates are estimated shared-frame metres, never simulator truth. Patches
retain capture IDs. Connectivity is rebuilt from measurement witnesses, so
changes in alignment never permanently weld two rooms together.
"""
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import math

import cv2
import numpy as np


@dataclass(eq=False)
class Patch:
    kind: str
    robot: str
    frame: str
    index: int
    normal: np.ndarray
    center: np.ndarray
    xyz: np.ndarray
    area: float


def extract(depth, K, pose, robot, frame, stride=4, *, kinds=('floor','wall')):
    """Require broad, connected, measured planar support, not a bounding box."""
    d = depth[::stride,::stride]
    y,x = np.indices(d.shape)
    valid = np.isfinite(d) & (d>.15) & (d<11.)
    z = np.where(valid,d,0.)
    p = np.stack(((x*stride-K[0,2])*z/K[0,0], (y*stride-K[1,2])*z/K[1,1], z),axis=-1)
    p = (p @ pose[:3,:3].T + pose[:3,3]).astype('float32')
    normals = np.zeros_like(p)
    normals[1:-1,1:-1] = np.cross(p[1:-1,2:]-p[1:-1,:-2], p[2:,1:-1]-p[:-2,1:-1])
    lengths = np.linalg.norm(normals,axis=2)
    normals /= np.maximum(lengths[:,:,None],1e-8)
    reliable = (cv2.erode(valid.astype('uint8'),np.ones((3,3),'uint8'))!=0) & (lengths>1e-8)
    # Deterministic hypotheses from interior samples, refined on all measured
    # inliers. The near-horizontal camera has access to gravity via odometry.
    masks, patches = [], []
    for kind in kinds:
        if kind not in ('floor','wall'):raise ValueError('Unknown structural surface kind')
        if kind=='floor':
            possible = reliable & (abs(normals[:,:,2])>.98) & (p[:,:,2]<pose[2,3]-.045)
        else:
            possible = reliable & (abs(normals[:,:,2])<.13)
        for attempt in range(10):
            ys,xs = np.nonzero(possible)
            if len(xs)<70:
                break
            use=np.linspace(0,len(xs)-1,min(64,len(xs)),dtype=int)
            probe=np.linspace(0,len(xs)-1,min(1500,len(xs)),dtype=int)
            pp=p[ys[probe],xs[probe]]
            nn=normals[ys[probe],xs[probe]]
            hn=normals[ys[use],xs[use]].copy()
            if kind=='wall':
                hn[:,2]=0.; hn/=np.maximum(np.linalg.norm(hn,axis=1)[:,None],1.e-6)
            else:
                hn[:]=[0,0,1]
            dc=np.einsum('ij,ij->i',hn,p[ys[use],xs[use]])
            votes=((abs(pp@hn.T-dc)<.030)&(abs(nn@hn.T)>.97)).sum(axis=0)
            best=int(votes.argmax()); n=hn[best]; offset=dc[best]
            mask=possible & (abs(p@n-offset)<.04) & (abs(normals@n)>.96)
            possible[mask]=False
            nc,cc,stats,_=cv2.connectedComponentsWithStats(mask.astype('uint8'),connectivity=8)
            for ci in np.flatnonzero(stats[1:,cv2.CC_STAT_AREA]>=60)+1:
                pix=cc==ci; points=p[pix]; center=np.median(points,axis=0)
                _,_,basis=np.linalg.svd(points[::max(1,len(points)//1024)]-center,full_matrices=False)
                normal=basis[-1]
                if kind=='wall' and abs(normal[2])>.15: continue
                if kind=='floor' and abs(normal[2])<.98: continue
                proj=(points-center)@basis[:2].T
                ext=np.ptp(np.percentile(proj,[3,97],axis=0),axis=0)
                # On this low camera wall tops commonly extend outside the FOV.
                if max(ext)<.80 or min(ext)<.30 or (kind=='wall' and np.ptp(points[:,2])<.50):continue
                # Occupied cells, not rectangle area, to reject long thin strips.
                cells,ix=np.unique(np.floor(proj/.105).astype(int),axis=0,return_index=True)
                if len(cells)<48:continue
                if len(ix)>650:ix=ix[np.linspace(0,len(ix)-1,650,dtype=int)]
                patches.append(Patch(kind,robot,frame,len(masks),normal,center,points[ix],len(cells)*.105**2))
                masks.append(pix)
    return patches, np.array(masks,dtype=bool).reshape(-1,*d.shape)


def agreement(a,b):
    if a.kind!=b.kind or a.frame==b.frame or abs(a.normal@b.normal)<math.cos(math.radians(5)):
        return 0.
    delta=a.center-b.center
    if max(abs(delta@a.normal),abs(delta@b.normal))>.065:return 0.
    if np.any(np.maximum(a.xyz.min(0),b.xyz.min(0))-np.minimum(a.xyz.max(0),b.xyz.max(0))>.14):return 0.
    def hits(a,b):
        distances,_=cv2.batchDistance(np.ascontiguousarray(a,np.float32),np.ascontiguousarray(b,np.float32),
                                      cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)
        return int((distances<.14**2).sum())
    na=hits(a.xyz,b.xyz)
    if na<15:return 0.
    nb=hits(b.xyz,a.xyz)
    if nb<15:return 0.
    cover=max(na/len(a.xyz),nb/len(b.xyz))
    return cover if cover>=.22 else 0.


def link_patches(patches):
    parents=list(range(len(patches)))
    def root(i):
        while i!=parents[i]:
            parents[i]=parents[parents[i]]; i=parents[i]
        return i
    contacts=[]
    for i,a in enumerate(patches):
        for j in range(i):
            b=patches[j]
            score=agreement(a,b)
            if not score:continue
            parents[root(j)]=root(i)
            if a.robot!=b.robot:contacts.append((i,j,score))
    groups=defaultdict(list); cross=defaultdict(list)
    for i,a in enumerate(patches):groups[root(i)].append(a)
    for i,j,s in contacts:cross[root(i)].append((patches[i],patches[j],s))
    result=[]
    for key,edges in cross.items():
        group=groups[key]
        by_robot=defaultdict(list)
        for a in group:by_robot[a.robot].append(dict(frame_id=a.frame,obs_id=str(a.index)))
        # Two separate observed capture pairs (no repeated single capture votes).
        views=defaultdict(set)
        for a,b,s in edges:
            views[a.robot].add(a.frame);views[b.robot].add(b.frame)
        # Ordered replay / acquisition: later observations agreeing with a
        # component don't rename it. On split only the anchor keeps the ID.
        first=group[0]
        ident=hashlib.sha256(str((first.robot,first.frame,first.index)).encode()).hexdigest()[:20]
        result.append(dict(id=ident,kind=group[0].kind,score=max(s for a,b,s in edges),
                           state='confirmed' if min(map(len,views.values()))>=2 else 'provisional',
                           members=[dict(robot_id=r,witnesses=w) for r,w in sorted(by_robot.items())],
                           measured_cross_contacts=len(edges)))
    return sorted(result,key=lambda x:x['id'])

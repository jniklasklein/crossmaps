"""Offline shared identity experiment on estimated poses and measured RGB-D masks.

No world/SDF, truth poses, object labels, room IDs, historical entity decisions,
or model names enter association. Tracks are bounded sets of *particular masks*;
neither surface IDs nor voxels are merged irreversibly.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np


@dataclass(eq=False)
class Observation:
    robot: str
    session: str
    fid: str
    sid: str
    xyz: np.ndarray
    center: np.ndarray
    low: np.ndarray
    high: np.ndarray
    scale: float
    lab: np.ndarray
    hist: np.ndarray
    origin: np.ndarray
    direction: np.ndarray
    salience: float
    boundary: float
    plane: float
    mask: object


def background_planes(depth,K):
    """Large coherent RGB-D planes in camera coordinates; no layout/world constants."""
    yy,xx=np.indices(depth.shape)
    zz=depth[::4,::4]
    pp=np.stack([(xx[::4,::4]*4-K[0,2])*zz/K[0,0],
                 (yy[::4,::4]*4-K[1,2])*zz/K[1,1],zz],axis=-1).reshape(-1,3)
    pp=pp[np.isfinite(pp).all(1)&(pp[:,2]>.12)&(pp[:,2]<12)]
    rng=np.random.default_rng(1201); planes=[]
    for _ in range(9):
        if len(pp)<55:break
        samples=pp[rng.integers(len(pp),size=(90,3))]
        normals=np.cross(samples[:,1]-samples[:,0],samples[:,2]-samples[:,0])
        normals/=np.maximum(1e-8,np.linalg.norm(normals,axis=1))[:,None]
        offsets=np.sum(normals*samples[:,0],axis=1)
        hits=np.abs(pp@normals.T-offsets)<.018
        j=int(np.argmax(hits.sum(0))); ids=hits[:,j]
        if int(ids.sum())<45:break
        q=pp[ids];pp=pp[~ids]
        mid=q.mean(0);_,_,v=np.linalg.svd(q-mid,full_matrices=False)
        span=np.ptp(np.percentile((q-mid)@v.T,[2,98],axis=0),axis=0)
        if span[0]>1.25 and span[1]>.65:planes.append((v[2],float(mid@v[2])))
    return planes


def observations(frame, pose, masks):
    stride=4
    dep=frame['depth'][::stride,::stride]; img=np.ascontiguousarray(frame['rgb'][::stride,::stride])
    if masks.ndim!=3 or masks.shape[1:]!=dep.shape or masks.dtype!=bool:
        raise ValueError('Need bool masks on the original [::4, ::4] grid')
    lab=cv2.cvtColor(img,cv2.COLOR_BGR2LAB)
    K=frame['K']; out=[];planes=background_planes(dep,K)
    for sid,mask in enumerate(masks):
        ys,xs=np.where(mask & (dep>.08) & (dep<12) & np.isfinite(dep))
        if len(xs)<10:continue
        # More distant background leakage should not extend the fitted cuboid.
        zz=dep[ys,xs]
        xx=(xs*stride-K[0,2])*zz/K[0,0]; yy=(ys*stride-K[1,2])*zz/K[1,1]
        camera_xyz=np.column_stack([xx,yy,zz])
        pts=camera_xyz@pose[:3,:3].T+pose[:3,3]
        lo,hi=np.percentile(pts,[4,96],axis=0)
        spans=np.sort(hi-lo)
        if spans[2]>3.0 or spans[1]>1.55:continue
        center=np.median(pts,axis=0)
        # Voxel-first stratification stops the dense near face dominating contact.
        ix=np.unique(np.floor(pts/.018).astype(np.int32),axis=0,return_index=True)[1]
        ix=np.sort(ix)
        if len(ix)>220:ix=ix[np.linspace(0,len(ix)-1,220,dtype=int)]
        p=np.ascontiguousarray(pts[ix],dtype=np.float32)
        if len(p)<4:continue
        cols=lab[ys,xs].astype(np.float32)
        # Coarse hue and brightness plus continuous medians allow modest exposure changes.
        bins=np.clip((cols/[48,22,22]).astype(int),0,[5,11,11])
        hist=np.bincount(bins[:,0]*144+bins[:,1]*12+bins[:,2],minlength=864)
        hist=np.sqrt(hist/hist.sum()).astype(np.float32)
        median=np.median(cols,axis=0)
        # Surface/colour continuation across the silhouette is negative evidence
        # for a bounded object (e.g. a tiny crop cut from a long wall).
        run=cv2.dilate(mask.astype('uint8'),np.ones((5,5),'uint8')).astype(bool) & ~mask
        rdep=dep[run]; rcol=lab[run].astype(np.float32)
        if len(rdep):
            dz=np.abs(rdep-np.median(zz)); dc=np.linalg.norm((rcol-median)*[.6,1,1],axis=1)
            sal=float(np.mean((dz>.065)|(dc>21)))
        else:sal=0.
        # Positive occluding contour (mask in FRONT of background), comparing
        # nearest inside/outside depth across the same boundary. Opposing sides
        # of a wall texture carry neither depth discontinuity nor closed volume.
        eroded=cv2.erode(mask.astype('uint8'),np.ones((3,3),'uint8')).astype(bool)
        rim=mask & ~eroded & np.isfinite(dep)
        outside=np.where(~mask & np.isfinite(dep),dep,0).astype(np.float32)
        farther=cv2.dilate(outside,np.ones((5,5),'uint8'))>dep+.045
        boundary=float(np.count_nonzero(rim&farther)/max(1,rim.sum()))
        plane=max((float(np.mean(np.abs(camera_xyz[ix]@n-h)<.025)) for n,h in planes),default=0.)
        out.append(Observation(str(frame['robot_id']),str(frame['session_id']),str(frame['id']),str(sid),
                               p,center,lo,hi,float(np.linalg.norm(hi-lo)),median,hist,
                               pose[:3,3].copy(),pose[:3,2].copy(),sal,boundary,plane,
                               np.flatnonzero(mask).astype(np.int32)))
    return out


def similarity(a,b,cross):
    if a.fid==b.fid:return 0.
    scale=min(a.scale,b.scale)
    rad=np.clip(.045+.12*scale,.05,.13) if cross else np.clip(.030+.085*scale,.033,.09)
    gap=np.maximum(0,np.maximum(a.low,b.low)-np.minimum(a.high,b.high))
    if np.linalg.norm(gap)>rad:return 0.
    delta=float(np.linalg.norm(a.center-b.center))
    if delta>min(.75,rad*1.8+.52*max(a.scale,b.scale)):return 0.
    col=float(np.linalg.norm((a.lab-b.lab)*[.62,1,1]))
    hist=float(a.hist@b.hist)
    if col>41 and hist<.44:return 0.
    appearance=.6*np.exp(-.5*(col/22)**2)+.4*hist
    if appearance<.42:return 0.
    da=cv2.batchDistance(a.xyz,b.xyz,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
    db=cv2.batchDistance(b.xyz,a.xyz,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0]
    hitsa,hitsb=da<rad*rad,db<rad*rad
    ca,cb=float(np.mean(hitsa)),float(np.mean(hitsb))
    if min(ca,cb)<.22 or max(ca,cb)<.54 or min(np.sum(hitsa),np.sum(hitsb))<3:return 0.
    residual=np.sqrt(np.median(np.concatenate((da[hitsa],db[hitsb]))))
    size=min(a.scale,b.scale)/max(a.scale,b.scale,.001)
    return float(.30*appearance+.23*min(ca,cb)+.16*max(ca,cb)+.17*(1-residual/rad)
                 +.08*size+.06*min(a.salience,b.salience))


def distinct(a,b):
    return a.fid!=b.fid and (np.linalg.norm(a.origin-b.origin)>.07 or
                             a.direction@b.direction<np.cos(np.deg2rad(5)))


def _assign(matrix, minimum):
    """Optional unmatched endpoints, not a forced perfect matching."""
    if not matrix.size:return []
    rows,cols=np.where(matrix>minimum)
    order=np.lexsort((cols,rows,-matrix[rows,cols]))
    taken_a=set();taken_b=set();out=[]
    for k in order:
        i,j=int(rows[k]),int(cols[k])
        if i not in taken_a and j not in taken_b:
            taken_a.add(i);taken_b.add(j);out.append((i,j))
    return out


def tracks_from_frames(frames):
    tracks=[]; centers=[]
    for obs in frames:
        if not obs:continue
        mat=np.zeros((len(obs),len(tracks)),dtype=np.float32)
        if tracks:
            index=np.asarray(centers)
            for i,o in enumerate(obs):
                for j in np.flatnonzero(np.sum((index-o.center)**2,axis=1)<.75**2):
                    tr=tracks[j]
                    if tr[0].robot!=o.robot or tr[0].session!=o.session:continue
                    # Anchor + bounded recent views. Never chain two distant ends
                    # through an intermediate partial look.
                    if np.linalg.norm(o.center-tr[0].center)>.09+.60*max(tr[0].scale,o.scale):continue
                    candidates=[tr[k] for k in sorted({0,len(tr)//2,len(tr)-1})]
                    mat[i,j]=max(similarity(o,v,False) for v in candidates)
        chosen=_assign(mat,.62); used=set()
        for i,j in chosen:
            used.add(i);o=obs[i]; tracks[j].append(o)
            centers[j]=np.median(np.stack([p.center for p in tracks[j]]),axis=0)
        for i,o in enumerate(obs):
            if i not in used:tracks.append([o]);centers.append(o.center.copy())
    return tracks


def representative(track,limit=8):
    """Prefer distinct geometry and salient views, independent of the partner."""
    rows=sorted(track,key=lambda o:(-o.salience-.35*o.boundary+.2*o.plane,o.fid,o.sid)); out=[]; rest=[]
    for o in rows:
        if all(distinct(o,p) for p in out):out.append(o)
        else:rest.append(o)
        if len(out)==limit:break
    return (out+rest)[:limit]


def _edge(aa,bb):
    scores=np.array([[similarity(a,b,True) for b in bb] for a in aa])
    pairs=sorted(((float(scores[i,j]),i,j) for i,j in zip(*np.where(scores>.62))),reverse=True)
    if not pairs:return None
    best,i,j=pairs[0]
    # A second independent view pair must reuse neither capture and include
    # some motion. Stationary copied captures cannot independently corroborate.
    ind=next(((s,h,k) for s,h,k in pairs if h!=i and k!=j and
               (distinct(aa[i],aa[h]) or distinct(bb[j],bb[k]))),None)
    evidence=[(i,j)]
    if ind:evidence.append(ind[1:])
    score=best+(.055*ind[0] if ind else 0.)
    return score,best,ind[0] if ind else 0.,evidence


def _overlaps(a,b):
    """Are endpoints alternative mask hypotheses? Co-visible disjoint masks
    are explicit negative evidence, not two fragments to union by proximity."""
    index={o.fid:o for o in b};positive=negative=0
    for p in a:
        q=index.get(p.fid)
        if q is None:continue
        ip=len(np.intersect1d(p.mask,q.mask,assume_unique=True))
        if ip>.68*min(len(p.mask),len(q.mask)):positive+=1
        if ip<.12*min(len(p.mask),len(q.mask)):negative+=1
    return positive>0 and positive>2*negative


def _duplicate(a,b):
    """A co-visible, disjoint pair contradicts suppression. For non-overlapping
    time windows require same-rover reciprocal close surface and colour support."""
    index={o.fid:o for o in b}
    if any(o.fid in index for o in a):return _overlaps(a,b)
    p=max(a,key=lambda o:len(o.mask));q=max(b,key=lambda o:len(o.mask))
    gap=float(np.linalg.norm(p.center-q.center));width=min(p.scale,q.scale)
    if gap>.04+.33*width:return False
    if np.linalg.norm((p.lab-q.lab)*[.6,1.,1.])>30 and p.hist@q.hist<.50:return False
    threshold=np.clip(.021+.045*width,.024,.047)
    cov=[]
    for x,y in ((p,q),(q,p)):
        d=cv2.batchDistance(x.xyz,y.xyz,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0]
        cov.append(float(np.mean(d<threshold**2)))
    return min(cov)>.52 and max(cov)>.78


def match_tracks(tracks):
    by=defaultdict(list)
    for t in tracks:by[t[0].robot].append(t)
    if len(by)!=2:return []
    names=sorted(by);left,right=([representative(t) for t in by[k]] for k in names)
    if not left or not right:return []
    index=np.array([np.median([o.center for o in t],axis=0) for t in right])
    mat=np.zeros((len(left),len(right)));details={}
    for i,a in enumerate(left):
        for j in np.flatnonzero(np.sum((index-np.median([o.center for o in a],axis=0))**2,axis=1)<.9**2):
            hit=_edge(a,right[j])
            if hit is not None:
                mat[i,j]=hit[0];details[i,j]=hit
    preds=[];raw=[]
    for i,j in _assign(mat,.65):
        score,best,secondary,pairs=details[i,j]
        # Strong matches in both directions win; retain ambiguous reciprocal
        # assignments only for review, even if the global assignment likes them.
        # Exclude competing proposals which the camera actually showed are
        # nested masks of the same sighting, rather than competing neighbours.
        alternatives=max([0.]+[mat[i,k] for k in np.flatnonzero(mat[i]>score-.09)
                              if k!=j and not _overlaps(by[names[1]][j],by[names[1]][k])]
                          +[mat[k,j] for k in np.flatnonzero(mat[:,j]>score-.09)
                              if k!=i and not _overlaps(by[names[0]][i],by[names[0]][k])])
        margin=score-alternatives
        vals=[]
        for track in (left[i],right[j]):
            vals.append(float(np.mean(sorted((.65*(1.-p.plane)+.35*p.boundary for p in track),reverse=True)[:3])))
        fg=min(vals)
        # Fixed on the development capture: strong symmetric contact plus
        # foreground evidence on BOTH rovers. Weak/planar alternatives stay
        # provisional and cannot create a shared identity.
        confirmed=best>=.90 and secondary>=.67 and margin>=-.007 and fg>.50
        members=[]
        for robot,track,used in [(names[0],left[i],set(h for h,k in pairs)),
                                 (names[1],right[j],set(k for h,k in pairs))]:
            members.append(dict(robot_id=robot,witnesses=[dict(frame_id=track[h].fid,obs_id=track[h].sid)
                                                         for h in sorted(used)]))
        key=json.dumps(members,sort_keys=True).encode()
        row=dict(id=hashlib.sha256(key).hexdigest()[:20],state='confirmed' if confirmed else 'provisional',
                 score=score,members=members,margin=float(margin),best=best,corroboration=secondary,
                 foreground=fg,observations=[len(left[i]),len(right[j])],
                 occluding_boundary=[float(np.mean([p.boundary for p in t])) for t in (left[i],right[j])],
                 plane_fraction=[float(np.mean([p.plane for p in t])) for t in (left[i],right[j])],
                 size=[float(np.median([p.scale for p in t])) for t in (left[i],right[j])])
        raw.append((i,j,row))
    ranked=sorted(raw,key=lambda r:(r[2]['state']!='confirmed',-(r[2]['score']+.22*r[2]['foreground']),r[2]['id']))
    kept=[]
    for i,j,row in ranked:
        if any(np.linalg.norm(left[i][0].center-left[ip][0].center)<1.4 and
               _duplicate(by[names[0]][i],by[names[0]][ip]) and
               _duplicate(by[names[1]][j],by[names[1]][jp]) for ip,jp in kept):continue
        preds.append(row);kept.append((i,j))
    return sorted(preds,key=lambda p:(p['state']!='confirmed',-p['score'],p['id']))


def replay(sim_dir,cache_root):
    from replay_part_links import load_inputs
    cv2.setNumThreads(1)
    b,frames,_=load_inputs(sim_dir)
    batches=[];skips=Counter()
    for f in frames:
        sub=b.submaps[f['submap_id']]
        if not sub['aligned']:
            skips['unaligned']+=1;continue
        rel=f.get('T_submap_camera')
        if rel is None:rel=np.linalg.inv(sub['T_local_submap'])@f['T_local_camera']
        file=cache_root/sim_dir.name/(f['id']+'.npz')
        if not file.is_file():raise ValueError(f'Missing dense observation cache: {file}')
        with np.load(file,allow_pickle=False) as z:
            if int(z['stride'])!=4 or str(z['frame_id'])!=f['id']:
                raise ValueError(f'Mismatched mask registration/identity: {file}')
            batches.append(observations(f,sub['T_world_submap']@rel,z['masks']))
    tracks=tracks_from_frames(batches)
    preds=match_tracks(tracks)
    return dict(schema=1,run_id=sim_dir.name,scope='fixed checkpoint aligned estimated poses',
                stats=dict(captures=len(frames),skips=dict(skips),observations=sum(map(len,batches)),
                           tracks=len(tracks),states=dict(Counter(p['state'] for p in preds))),
                predictions=preds)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('sim_dir',type=Path)
    p.add_argument('--cache-root',type=Path,default=Path('/private/tmp/crossmaps-dense-observations-v1'))
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();result=replay(args.sim_dir.resolve(),args.cache_root)
    args.out.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
    print(json.dumps(result['stats']))

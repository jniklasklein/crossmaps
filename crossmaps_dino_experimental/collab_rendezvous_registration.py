"""Local revalidation of existing cross-rover RGB-D measurements, not a pose prior.

The grid audit is independent of object IDs, segments and the matched feature
coordinates. No object correspondences or ground truth participate in fitting a
transform. All transforms use the backend's source-to-target convention.
"""
from dataclasses import dataclass
from itertools import combinations
import cv2
import numpy as np

from collab_geometry import pose_delta, valid_transform


def _grid(frame):
    depth=frame['depth'];rgb=frame['rgb'];h,w=depth.shape
    if rgb.shape[:2]!=(h,w) or min(h,w)<32:return None
    # Fixed offset lattice: O(1200) points regardless of sensor resolution.
    y,x=np.meshgrid(np.linspace(4,h-5,27,dtype=int),np.linspace(4,w-5,43,dtype=int),indexing='ij')
    y,x=y.ravel(),x.ravel();z=depth[y,x]
    neighbor=np.stack([depth[y+dy,x+dx] for dy,dx in ((-2,0),(2,0),(0,-2),(0,2))])
    valid=(z>.20)&(z<7)&np.all(np.isfinite(neighbor)&(np.abs(neighbor-z)<.06),axis=0)
    y,x,z=y[valid],x[valid],z[valid];k=frame['K']
    points=np.column_stack(((x-k[0,2])*z/k[0,0],(y-k[1,2])*z/k[1,1],z))
    return points,rgb[y,x].astype(np.float32),np.minimum(2,3*y//h)*4+np.minimum(3,4*x//w)


def _residual(grid,target,relative):
    p,color,_=grid
    p=p@relative[:3,:3].T+relative[:3,3]
    k=target['K'];dep=target['depth'];h,w=dep.shape
    uv=np.rint(p[:,:2]/np.maximum(.05,p[:,2:])*[k[0,0],k[1,1]]+[k[0,2],k[1,2]]).astype(int)
    valid=(p[:,2]>.12)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
    x,y=np.clip(uv,(0,0),(w-1,h-1)).T;z=dep[y,x]
    valid&=np.isfinite(z)&(z>.15)
    dz=z-p[:,2]; col=np.mean(np.abs(target['rgb'][y,x].astype(np.float32)-color),axis=1)
    loss=.5*np.minimum(1,np.abs(dz)/.10)+.5*np.minimum(1,col/40)
    return valid,dz,loss


def _direction(grid,target,before,after):
    if grid is None:return None
    a,az,la=_residual(grid,target,before);b,bz,lb=_residual(grid,target,after)
    valid=a&b&((az>=-.10)|(bz>=-.10))  # Identical denominator, don't reward hiding a wall.
    cells=grid[2]
    gain=[]; error=[]
    for cell in range(12):
        mask=valid&(cells==cell)
        if mask.sum()>=12:
            gain.append((cell,float(np.mean(la[mask]-lb[mask]))))
            error.append(float(np.mean(lb[mask])))
    if len(gain)<5 or valid.sum()<125:return None
    wins=[c for c,v in gain if v>=.018]
    # Scores must improve across the frame, not just one object/one image strip.
    return dict(samples=int(valid.sum()),cells=len(gain),won=len(wins),rows=len({c//4 for c in wins}),
                cols=len({c%4 for c in wins}),gain=float(np.mean([v for _,v in gain])),
                loss=float(np.mean(error)),bad=sum(v<-.035 for _,v in gain))


def _supported(audit):
    return (audit is not None and audit['won']>=3 and audit['rows']>=2 and audit['cols']>=2 and
            audit['gain']>=.022 and audit['loss']<=.28 and audit['bad']<=1)


def _off_plane(grid,residual):
    """Require actual jointly observed depth relief, not a textured single plane.

    Test the central spread along the weakest 3-D axis of agreeing returns.
    Unsupported rays, a single range spike and disocclusion boundaries aren't
    evidence that a repeating wall determines displacement along the wall.
    """
    ok,dz,loss=residual
    pts=grid[0][ok & (np.abs(dz)<.08) & (loss<.3)]
    if len(pts)<100:return False
    centered=pts-pts.mean(axis=0)
    _,axes=np.linalg.eigh(centered.T@centered)
    lo,hi=np.quantile(centered@axes[:,0],(.15,.85))
    return hi-lo>.06


def _compete(grid,target,nominal,alternate):
    a,az,la=nominal;b,bz,lb=_residual(grid,target,alternate)
    valid=a&b&((az>=-.08)|(bz>=-.08))
    cells=grid[2][valid];count=np.bincount(cells,minlength=12);used=count>=10
    if used.sum()<6 or valid.sum()<100:return None
    gain=np.bincount(cells,weights=lb[valid]-la[valid],minlength=12)[used]/count[used]
    return float(gain.mean()),float(np.mean(gain<-.008))


def _local_optimum(s,gs,t,gt,measured,before):
    """Audit, never optimize: is the *existing* loop at a stable local minimum?

    A biased location can improve on an even worse old pose. Compare small
    object-independent translations and rotations in all three camera axes,
    equally weighted spatial cells in each camera, with identical rays for
    each comparison. Do NOT use a winning alternate as a new measurement.
    """
    forward=_residual(gs,t,measured);reverse=_residual(gt,s,np.linalg.inv(measured))
    if not (_off_plane(gs,forward) and _off_plane(gt,reverse)):return False
    # Don't break translational symmetry by preferring the only measured loop
    # family the retrieval scheduler happened to check. The equally distant
    # opposite drift hypothesis must be measurably worse in BOTH cameras.
    mirror=before@np.linalg.inv(measured)@before
    antipodes=(_compete(gs,t,forward,mirror),_compete(gt,s,reverse,np.linalg.inv(mirror)))
    if any(alt is None or alt[0]<=.01 for alt in antipodes):return False
    informative=0
    for axis in range(6):
        margin=[]
        for sign in (-1,1):
            shift=np.eye(4)
            if axis<3:shift[axis,3]=sign*.045
            else:shift[:3,:3]=cv2.Rodrigues(np.eye(3)[axis-3]*sign*np.deg2rad(1.8))[0]
            alt=measured@shift
            a=_compete(gs,t,forward,alt);b=_compete(gt,s,reverse,np.linalg.inv(alt))
            if a is None or b is None or (max(a[0],b[0])<-.003 and min(a[1],b[1])>=.33):
                return False
            margin.append(min(a[0],b[0]))
        if axis<3:informative+=min(margin)>.005
    return informative>=2


@dataclass
class _Loop:
    eid:str
    s:dict
    t:dict
    ws:np.ndarray
    wt:np.ndarray
    delta:np.ndarray


class RendezvousRegistration:
    """Snapshot-scoped, read-only estimator. Instantiate anew after a pose/evidence revision.

    correction(s,t) left-multiplies s's world pose for this frame pair only.
    validated_edges() lists existing, individually scene-checked loops supported
    by a second independent, scene-checked loop, not a persistent world transform.
    """
    def __init__(self,backend,poses=None):
        self.backend=backend
        # If supplied, ONLY the freshly baseline-solved component is anchored.
        # In particular, don't project using an old/stale submap pose for a
        # missing node while a graph withdrawal or component split is running.
        self._baseline=poses
        self._grids={};self._cache={};self._poses={};self._edges=[]
        self._pairs=[]
        if backend.config.get('shadow_mode'):
            return
        frames=backend.keyframes
        # Start with bounded inactive loop evidence only. Neither an operator
        # veto nor a previously superseded loop is a local drift proposal.
        pool=[]; allowed={}
        vetoed={frozenset((e.get('source_frame'),e.get('target_frame')))
                for e in backend.constraints.values() if e.get('kind')=='loop' and
                e.get('operator_decision') and not e.get('active')}
        for e in backend.constraints.values():
            if (e.get('kind')!='loop' or e.get('state')!='conflicting' or e.get('active') or
                e.get('operator_decision') or e.get('reason')!='disagrees_with_accepted_alignment' or
                not str(e.get('provenance','')).startswith('rgbd_')):continue
            s,t=(frames.get(e.get(k+'_frame')) for k in ('source','target'))
            if s is None or t is None or not self._sessions(s,t):continue
            if frozenset((s['id'],t['id'])) in vetoed:continue
            if (s['source_id'],t['source_id'])!=(e.get('source_session'),e.get('target_session')):continue
            session_pair=tuple(sorted((s['source_id'],t['source_id'])))
            if session_pair not in allowed:
                allowed[session_pair]=not (backend._revision_pairs.get(backend._revision_key(session_pair),{}).get('hold') or backend._revision_pin(session_pair))
            if not allowed[session_pair]:continue
            q=e.get('verification_quality') or {}
            if (q.get('inliers',0)<18 or q.get('rmse',1)>.055 or
                min(q.get('image_cells',0),q.get('target_image_cells',0))<3 or
                min(q.get('overlap_source',0),q.get('overlap_target',0))<.25):continue
            pool.append((max(s['stamp_ns'],t['stamp_ns']),e,s,t))
        for _,e,s,t in sorted(pool,key=lambda x:(-x[0],x[1]['id']))[:32]:
            ws,wt=self._pose(s),self._pose(t)
            if ws is None or wt is None:continue
            try:m=valid_transform(e.get('T_targetcamera_sourcecamera'))
            except (TypeError,ValueError):continue
            if s['robot_id']>t['robot_id']:s,t,ws,wt,m=t,s,wt,ws,np.linalg.inv(m)
            delta=wt@m@np.linalg.inv(ws);d,a=pose_delta(ws,delta@ws)
            if not .035<=d<=.30 or a>.105:continue
            obs=_Loop(e['id'],s,t,ws,wt,delta)
            if self._audit(s,t,ws,wt,delta) and _local_optimum(s,self._grids[s['id']],t,self._grids[t['id']],m,
                                                               np.linalg.inv(wt)@ws):
                self._edges.append(obs)
        for a,b in combinations(self._edges,2):
            if (self._near(a.s,b.s) and self._near(a.t,b.t) and a.s['stamp_ns']!=b.s['stamp_ns'] and
                    a.t['stamp_ns']!=b.t['stamp_ns'] and
                    (backend._distinct_views(a.s,b.s) or backend._distinct_views(a.t,b.t)) and
                    self._agree(a.delta,b.delta,a.ws) and self._agree(a.delta,b.delta,b.ws)):
                self._pairs.append((a,b))
        # If incompatible families are both locally corroborated, do not add
        # EITHER to PGO. Screen the whole connected rendezvous (not just the
        # directly conflicting pair), so one bridge can't admit both families.
        self._pairs=self._unambiguous(self._pairs)

    def _sessions(self,s,t):
        return (s['robot_id']!=t['robot_id'] and all(
            self.backend.robots.get(f['robot_id'])==f['source_id'] for f in (s,t)))

    def _pose(self,f):
        k=f['id']
        if self._baseline is not None:
            return self._baseline.get(k)
        if k not in self._poses:
            sm=self.backend.submaps.get(f['submap_id'])
            self._poses[k]=sm['T_world_submap']@f['T_submap_camera'] if sm and sm['aligned'] else None
        return self._poses[k]

    def _unambiguous(self,pairs):
        rows={row.eid:row for pair in pairs for row in pair}
        adjacency={k:set() for k in rows}
        contested=set()
        for a,b in combinations(rows.values(),2):
            if self._near(a.s,b.s) and self._near(a.t,b.t):
                adjacency[a.eid].add(b.eid);adjacency[b.eid].add(a.eid)
                if not (self._agree(a.delta,b.delta,a.ws) and self._agree(a.delta,b.delta,b.ws)):
                    contested.update((a.eid,b.eid))
        todo=list(contested)
        while todo:
            for k in adjacency[todo.pop()]-contested:
                contested.add(k);todo.append(k)
        return [(a,b) for a,b in pairs if a.eid not in contested and b.eid not in contested]

    def _audit(self,s,t,ws,wt,delta):
        for f in (s,t):
            if f['id'] not in self._grids:
                if len(self._grids)>=192:return False
                self._grids[f['id']]=_grid(f)
        before=np.linalg.inv(wt)@ws;after=np.linalg.inv(wt)@delta@ws
        return (_supported(_direction(self._grids[s['id']],t,before,after)) and
                _supported(_direction(self._grids[t['id']],s,np.linalg.inv(before),np.linalg.inv(after))))

    @staticmethod
    def _near(a,b):
        if a['source_id']!=b['source_id'] or abs(a['stamp_ns']-b['stamp_ns'])>45e9:return False
        d,r=pose_delta(a['T_local_camera'],b['T_local_camera'])
        return d<=1.0 and r<=.65

    @staticmethod
    def _agree(a,b,at):
        d,r=pose_delta(a@at,b@at)
        return d<=.045 and r<=.035

    def validated_edges(self):
        return tuple(sorted({e.eid for pair in self._pairs for e in pair}))

    def correction(self,source_frame_id,target_frame_id):
        if not self._pairs:return None
        s,t=(self.backend.keyframes.get(fid) for fid in (source_frame_id,target_frame_id))
        if s is None or t is None or not self._sessions(s,t):return None
        reverse=s['robot_id']>t['robot_id']
        if reverse:s,t=t,s
        key=(s['id'],t['id'])
        if key not in self._cache:
            if len(self._cache)>=2048:return None
            self._cache[key]=None
            ws,wt=self._pose(s),self._pose(t)
            if ws is None or wt is None:return None
            nearby={e.eid:e for pair in self._pairs if all(self._near(s,e.s) and self._near(t,e.t) for e in pair) for e in pair}
            if len(nearby)<2:return None
            group=list(nearby.values())
            # One compact family only. Do not choose between nearby competing
            # measured poses by testing which better fits the target entity.
            if any(not self._agree(a.delta,b.delta,ws) for a,b in combinations(group,2)):return None
            def residual(row):
                return sum(sum(pose_delta(row.delta@ws,other.delta@ws)) for other in group)
            best=min(group,key=lambda e:(residual(e),e.eid))
            if self._audit(s,t,ws,wt,best.delta):self._cache[key]=best.delta
        delta=self._cache[key]
        return None if delta is None else np.linalg.inv(delta) if reverse else delta.copy()

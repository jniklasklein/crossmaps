"""Compact source-local graph of previously measured recovered objects.

Identity and existence are decided by ObjectRecovery; this adapter gives
consumers a source/session-scoped node and measured 3-D support, never a global
ID or a license to merge segments. Coordinates cover the currently visible
surface only, not a guessed complete object bounding box.
"""
import numpy as np


class RecoveryObservations:
    def __init__(self):
        self.nodes={}

    def update(self, robot, session, stamp, state, raw, pred, ids, depth, K, pose, step):
        indices={t.name:t for t in state.tracks.values()}
        self.nodes={k:v for k,v in self.nodes.items() if k in indices}
        changed=((raw==0)|(raw==-1))&(pred>0)
        current=set()
        for slot in np.unique(pred[changed]):
            name=ids[slot-1]
            tr=indices.get(name)
            if tr is None:continue # Existing native owner, not a new local object.
            iy,ix=np.nonzero(changed & (pred==slot))
            y,x=iy*step,ix*step
            z=depth[y,x];ok=np.isfinite(z)&(z>0)
            if not ok.any():continue
            x,y,z=x[ok],y[ok],z[ok]
            pts=np.stack(((x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z),axis=1)
            pts=pts @ pose[:3,:3].T + pose[:3,3]
            record=self.nodes.get(name,{})
            current.add(name)
            self.nodes[name]=dict(local_id=name,source_key=[str(robot),str(session),name],
                first_observed_stamp_ns=record.get('first_observed_stamp_ns',int(stamp)),
                last_observed_stamp_ns=int(stamp),measured_capture_count=record.get('measured_capture_count',0)+1,
                measured_grid_sites=len(z),support_centroid_local_m=np.median(pts,axis=0).round(4).tolist(),
                independent_track_views=len(tr.views))
        return dict(robot_id=str(robot),session_id=str(session),capture_stamp_ns=int(stamp),
            scope='local_measured_object_hypotheses',nodes=[dict(v,observed_now=k in current)
                                                           for k,v in sorted(self.nodes.items())])

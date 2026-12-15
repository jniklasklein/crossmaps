"""E13: score only frozen proposals, with E12 and gravity-aligned diagnostics."""
import numpy as np
from collab_evaluation import error
from roman_adapter import T_BODY_DEPTH, T_DEPTH_COLOR


FLU_RDF = np.array([[0,0,1,0],[-1,0,0,0],[0,-1,0,0],[0,0,0,1.]])
LOCAL_FROM_FLU = np.linalg.inv(FLU_RDF@T_BODY_DEPTH@T_DEPTH_COLOR)
LABEL_FROM_FLU = np.linalg.inv(FLU_RDF@T_DEPTH_COLOR)


def flat(T):
    """Gravity-aligned FLU submap frame: keep all of xyz, remove roll and pitch."""
    R = np.eye(4)
    x,y = T[:2,0]/np.linalg.norm(T[:2,0])
    R[:2,:2] = [[x,-y],[y,x]]
    R[:3,3] = T[:3,3]
    return R


def scores(rows,frames,labels):
    poses = {f['id']:f['T_local_camera'] for f in frames}
    by_arm = {}
    for pick in rows:
        a,b = pick['ids']
        for k,ref in labels.items():
            if ref[a] is None or ref[b] is None:
                continue
            gt = np.linalg.inv(ref[b])@ref[a]
            for arm in ('coarse','plane','local'):
                if arm in pick:
                    by_arm.setdefault(k+'_'+arm,[]).append(error(pick[arm],gt))
            if k!='reference':
                continue
            # ROMAN comparison: remove roll/pitch from original FLU VIO and CSV
            # *before* composing the submap transforms. No extrinsics fitted.
            a_gt,b_gt = (flat(np.array(ref[idx])@LABEL_FROM_FLU) for idx in (a,b))
            a_odo,b_odo = (flat(poses[idx]@LOCAL_FROM_FLU) for idx in (a,b))
            for arm in ('map_coarse','map_local'):
                if arm not in pick:
                    continue
                est = np.linalg.inv(b_odo)@pick[arm]@a_odo
                gt = np.linalg.inv(b_gt)@a_gt
                by_arm.setdefault('gravity_'+arm,[]).append(error(est,gt))
    out = {}
    for k,values in by_arm.items():
        data = np.array(values)
        shift,angle = data.T
        out[k] = dict(scored=len(data),errors=data,
                      median=np.median(data,axis=0),rmse=np.sqrt(np.mean(data**2,axis=0)),
                      within_10cm_5deg=int(((shift<=.1)&(angle<=5.)).sum()),
                      within_1m_5deg=int(((shift<=1.)&(angle<=5.)).sum()))
    return out

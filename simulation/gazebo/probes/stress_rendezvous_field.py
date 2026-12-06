"""Independent read-only negative-control test of scene-validated loop promotion.

Perturb every eligible measured transform by an identical source-camera offset
(a competing local family, not random one-off noise). Also test plausible
wrong motions on an analytically rendered periodic planar surface. No oracle
enters the estimator. The independent run judge enters only after prediction.
"""
import argparse
import copy
import json
import math
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import cv2
from replay_part_links import load_inputs
from collab_geometry import pose_delta
from collab_rendezvous_registration import RendezvousRegistration


def shift(x=0.,yaw=0.):
    t=np.eye(4);t[0,3]=x;t[:3,:3]=cv2.Rodrigues(np.array([0.,math.radians(yaw),0.]))[0]
    return t


def periodic_case(both=False,rich=False,layered=False):
    """Two measurements of 8 cm drift versus an exactly periodic 16 cm wall.

    True registration: delta +.08. Wrong alias: -.08. Neither candidate was
    selected by the simulator truth. This is intentionally an adversarial scene,
    not a fidelity claim about any saved maze capture.
    """
    h,w=180,320; fx=250.;period=.16;yy,xx=np.mgrid[:h,:w]
    depth=np.where(yy>=h//2,1.5,2.5).astype(np.float32) if layered else np.full((h,w),2.,np.float32)
    k=np.array([[fx,0,(w-1)/2],[0,fx,(h-1)/2],[0,0,1.]])
    frames={};edges={}
    for side,r in enumerate(('a','b')):
        for i in range(4):
            # Camera samples at 0.20 m increments. Simulated source-A optical
            # position is 8 cm higher than its locally estimated position.
            actual_x=i*.20+(.08 if not side else 0.)
            world_x=(xx-k[0,2])*depth/fx+actual_x
            phase=2*np.pi*(world_x/period+yy/64.)
            grey=(128+111*np.sin(phase)).astype(np.uint8)
            rgb=np.stack([grey,np.roll(grey,4,axis=0),np.roll(grey,-5,axis=0)],axis=2)
            if rich:  # A scene with a unique nonperiodic stripe arrangement.
                rgb[:,:,1]=(128+122*np.sin(2.3*world_x**2+23*world_x+yy/51.)).astype(np.uint8)
            fid=r+str(i);active=shift(i*.20)
            frames[fid]=dict(id=fid,robot_id=r,session_id=r,source_id=r,submap_id=r,T_submap_camera=active,
                   T_local_camera=active,stamp_ns=int((i+1)*2e9),rgb=rgb,depth=depth,K=k)
    for i in range(4):
        # Two independent candidate loops in each putative family. Each pair is
        # entered as if it had already passed the native feature verifier.
        true_family=both and (i%2==1)
        eid=('correct-' if true_family else 'wrong-')+str(i)
        edges[eid]=dict(id=eid,kind='loop',state='conflicting',active=False,reason='disagrees_with_accepted_alignment',
            source_frame='a'+str(i),target_frame='b'+str(i),source_session='a',target_session='b',
            provenance='rgbd_depth_ransac',T_targetcamera_sourcecamera=shift(.08 if true_family else -.08),
            verification_quality=dict(inliers=38,rmse=.015,image_cells=8,target_image_cells=7,
                                      overlap_source=.8,overlap_target=.75))
    b=SimpleNamespace(config=dict(shadow_mode=False),keyframes=frames,constraints=edges,robots={'a':'a','b':'b'},_revision_pairs={},
         _revision_key=lambda p:'|'.join(p),_revision_pin=lambda p:False,
         submaps={r:dict(aligned=True,T_world_submap=np.eye(4)) for r in ('a','b')},
         _distinct_views=lambda s,t:pose_delta(s['T_local_camera'],t['T_local_camera'])[0]>.15 and
                                  float(np.mean(np.abs(s['rgb'].astype(float)-t['rgb'])))>5.)
    reg=RendezvousRegistration(b)
    return dict(eligible=len(edges),validated=list(reg.validated_edges()),
                corrections=[reg.correction('a'+str(i),'b'+str(i)) is not None for i in range(4)])


def saved_run(d,expanded=False):
    b,frames,_=load_inputs(d);frames={f['id']:f for f in frames}
    initial=len([e for e in b.constraints.values() if e.get('state')=='conflicting'])
    arms={};holdout=[]
    ds={f'{dx:+.2f}m,{theta:+.0f}deg':shift(dx,theta)
        for dx,theta in ((0,0),(-.16,0),(-.08,0),(.08,0),(.16,0),(0,-4.),(0,4.))}
    if expanded:
        for j,axis in enumerate('xyz'):
            for off in (-.16,-.08,-.04,.04,.08,.16):
                v=np.eye(4);v[j,3]=off;ds[f'{axis}:{off:+.2f}m']=v
            for off in (-4.,-2.,2.,4.):
                v=np.eye(4);v[:3,:3]=cv2.Rodrigues(np.eye(3)[j]*np.deg2rad(off))[0]
                ds[f'{axis}:{off:+.0f}deg']=v
    for mode,mod in ds.items():
        alt=copy.copy(b);alt.constraints={}
        for k,e in b.constraints.items():
            if e.get('state')=='conflicting' and 'T_targetcamera_sourcecamera' in e:
                m=np.asarray(e['T_targetcamera_sourcecamera'])
                if e['source_frame'] in frames and frames[e['source_frame']]['robot_id']=='rover_a':
                    m=m@mod
                else:m=np.linalg.inv(np.linalg.inv(m)@mod)
                e=dict(e,T_targetcamera_sourcecamera=m)
            alt.constraints[k]=e
        reg=RendezvousRegistration(alt);valid=reg.validated_edges()
        if mode=='+0.00m,+0deg' and valid:
            used={e[k] for eid in valid for e in (alt.constraints[eid],) for k in ('source_frame','target_frame')}
            for s in frames.values():
                if s['id'] in used or s['robot_id']!='rover_a':continue
                for t in frames.values():
                    if t['id'] in used or t['robot_id']!='rover_b':continue
                    if not any(all(reg._near(s,e.s) and reg._near(t,e.t) for e in pair) for pair in reg._pairs):
                        continue  # don't spend the per-snapshot query budget on distant negative controls
                    delta=reg.correction(s['id'],t['id'])
                    if delta is not None:
                        ws,wt=reg._pose(s),reg._pose(t)
                        holdout.append((s['id'],t['id'],np.linalg.inv(wt)@ws,np.linalg.inv(wt)@delta@ws))
        predicted=[]
        for eid in valid:
            e=alt.constraints[eid];s,t=e['source_frame'],e['target_frame']
            predicted.append((eid,s,t,np.array(e['T_targetcamera_sourcecamera'])))
        arms[mode]=predicted
    truth={k:np.array(v['T_world_camera']) for k,v in json.loads((d/'probe-keyframe-truth.json').read_bytes())['frames'].items()}
    result={}
    for mode,items in arms.items():
        errors=[pose_delta(np.linalg.inv(truth[t])@truth[s],m) for eid,s,t,m in items]
        result[mode]=dict(n=len(items),
           max_translation_cm=round(max([0.]+[100*v[0] for v in errors]),1) if items else None,
           max_rotation_deg=round(max([0.]+[math.degrees(v[1]) for v in errors]),2) if items else None)
    judged=[]
    for s,t,old,new in holdout:
        target=np.linalg.inv(truth[t])@truth[s]
        fmt=lambda pair:[round(100*pair[0],2),round(math.degrees(pair[1]),2)]
        judged.append(dict(a=s,b=t,graph_cm_deg=fmt(pose_delta(target,old)),local_cm_deg=fmt(pose_delta(target,new))))
    return dict(run=d.name,conflicting=initial,arms=result,unseen_endpoint_pairs=judged)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('runs',type=Path,nargs='*')
    p.add_argument('--all-axes',action='store_true');args=p.parse_args()
    for rich in (False,True):
        for both in (False,True):
            for layered in (False,True):
                print(json.dumps(dict(periodic_wall=True,both=both,nonperiodic_color=rich,two_depths=layered,
                                      **periodic_case(both,rich,layered))),flush=True)
    for d in args.runs:print(json.dumps(saved_run(d,args.all_axes)),flush=True)

"""Explain the source of a missed compact observation, after decisions are frozen."""
import argparse
import json
import math
from pathlib import Path
import sys
import cv2
import numpy as np

from replay_part_links import load_inputs
from score_local_segmentation import replay_sources
from collab_patch_reacquisition import ReacquiringCompactPartTracks,visible
from collab_compact_parts import CompactPartTracks
from collab_mask_tracks import _known_owner,_seeds
from collab_contact_regions import candidates
from collab_part_appearance import capture_dino
from object_truth import ObjectTruth


def audit(path,robot,owners,target):
    backend,frames,_=load_inputs(path);frames=[f for f in frames if f['robot_id']==robot]
    snapshots={}
    class Trace(ReacquiringCompactPartTracks):
        def observe(self,**kwargs):
            before=dict(self.tracks); data={}
            def record(frame,event,_):
                if event=='return' and frame.f_code is CompactPartTracks.observe.__code__:data.update(frame.f_locals)
            prior=sys.getprofile();sys.setprofile(record)
            try:out=super().observe(**kwargs)
            finally:sys.setprofile(prior)
            if not set(owners)&(self.tracks.keys()|before.keys()):return out
            old=data['old'];rows=[]
            for i,(p,m,step) in enumerate(data['patches']):
                assigned=next((k for k,t in self.tracks.items() if t[1] is p),None);s=data['sim'][i]
                best=int(s.argmax()) if len(s) else None
                rows.append((m,p,dict(owner=assigned,event='birth' if assigned is not None and assigned not in before else
                                'update' if assigned is not None else 'abstained',span=round(p.radius,3),
                                best=None if best is None else [old[best],round(float(s[best]),3)],
                                owner_scores={k:round(float(s[old.index(k)]),3) for k in owners if k in old})))
            snapshots[kwargs['stamp_ns']]=(before,dict(self.tracks),out,rows,kwargs)
            return out
    replay_sources(frames,{'compact','boundaries'},compact_tracker=Trace)
    scene=ObjectTruth.from_sdf(path/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    target_num=next(i for i,n in scene.instances.items() if n==target)
    truth=json.loads((path/'probe-keyframe-truth.json').read_bytes())['frames'];result=[]
    for f in frames:
        if f['stamp_ns'] not in snapshots:continue
        before,tracks,out,rows,kw=snapshots[f['stamp_ns']]
        z0,K,pose,stamp=f['depth'],f['K'],f['T_local_camera'],f['stamp_ns']
        step=max(2,math.ceil(max(z0.shape[1]/320,z0.shape[0]/192)))
        z=z0[::step,::step];h,w=z.shape
        label=scene.label(z0,K,truth[f['id']]['T_world_camera'],stride=step)
        n=(label==target_num).sum()
        if n<10:continue
        def score(mask):
            i=((label==target_num)&mask).sum()
            return i/max(1,n+(mask&(label>=0)).sum()-i)
        seeds=_seeds(kw['existing_surfaces'],K,z,step);lab=cv2.cvtColor(f['rgb'][::step,::step],cv2.COLOR_BGR2LAB)
        best=[]
        for rid,flat in enumerate(candidates(f['rgb'],z0,step)):
            y,x=np.divmod(flat,w); m=np.zeros((h,w),bool);m.ravel()[flat]=True
            iou=score(m)
            if iou<.10:continue
            zz=z[y,x];xyz=np.column_stack(((x*step-K[0,2])*zz/K[0,0],(y*step-K[1,2])*zz/K[1,1],zz))
            span=np.linalg.norm(np.ptp(np.quantile(xyz,[.03,.97],axis=0),axis=0))
            p=np.ascontiguousarray(xyz[np.linspace(0,len(xyz)-1,min(128,len(xyz)),dtype=int)]@pose[:3,:3].T+pose[:3,3],np.float32)
            desc=capture_dino(kw['dense'],xyz,K)
            color=np.median(lab[y,x],axis=0)
            expanded=cv2.dilate(m.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
            tests={}
            for k in owners:
                if k not in tracks:continue
                orig,last,ts,born=tracks[k]; radius=min(.035,.020+.042*min(orig.radius,last.radius))
                v=[visible(a.p,pose,K,z,step) for a in (orig,last)]
                ds=[cv2.batchDistance(p,a.p,cv2.CV_32F,normType=cv2.NORM_L2SQR,K=1)[0][:,0] for a in (orig,last)]
                tests[k]=dict(mature=bool(ts>born),visible=[0 if a is None else len(a) for a in v],
                    enclosure=[0 if a is None else round(float(expanded.ravel()[a].mean()),2) for a in v],
                    region_on_prior=round(float((np.minimum(*ds)<radius**2).mean()),2),
                    dino=None if desc is None else round(float(min(a.dino@desc for a in (orig,last))),2),
                    lab=round(float(max(np.linalg.norm((a.color-color)*[.6,1.,1.]) for a in (orig,last))),1),
                    distance_m=round(float(max(np.linalg.norm(a.mid-np.median(p,axis=0)) for a in (orig,last))),3))
            best.append(dict(iou=round(float(iou),2),span_m=round(float(span),3),
                             clipped=bool(min(x.min(),y.min(),w-x.max()-1,h-y.max()-1)==0),
                             veto_known=bool(_known_owner(m,seeds)),tests=tests))
        selected=[dict(iou=round(float(score(m)),2),**info) for m,_,info in rows if score(m)>.10 or info['owner'] in owners]
        state={k:dict(first_span=round(t[0].radius,3),last_span=round(t[1].radius,3),age_s=round((stamp-t[2])*1e-9,1),
                      emitted=any(w['entity_id']=='mask:part:'+str(k) for w in out[0]),new=k not in before)
               for k,t in tracks.items() if k in owners}
        result.append(dict(frame=f['id'],seq=f['seq'],target_pixels=int(n),state=state,selected=selected,
                           best_raw=sorted(best,key=lambda a:-a['iou'])[:4]))
    return dict(run=path.name,robot=robot,target=target,rgbd_stride=step,views=result)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('--robot',required=True)
    p.add_argument('--owners',nargs='+',required=True,type=int);p.add_argument('--target',required=True);p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.output and (a.output.exists() or '.runtime' in a.output.resolve().parts):p.error('Choose fresh path outside recordings')
    out=json.dumps(audit(a.run,a.robot,a.owners,a.target),indent=2,allow_nan=False)
    if a.output:
        with a.output.open('x') as dest:dest.write(out+'\n')
    else:print(out)

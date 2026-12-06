"""Show original sensor evidence behind the 110-capture crate competition.

Illustration, not another accuracy score. Use each local owner's actual last
five evidence captures at prefix 109. Pick the most adjudicated crate points
for the crate examples, most adjudicated pot points for the competing track.
The image never feeds back into tracking, arbitration or candidate selection.
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from replay_part_links import load_inputs
from object_truth import ObjectTruth
from score_entities import POLICY, surface_votes


def render(run):
    b,frames,_=load_inputs(run)
    if run.name!='20261130-132824-53854' or len(frames)!=110:raise ValueError('This example is tied to the scored crate run')
    capture_index={f['id']:n for n,f in enumerate(frames,1)}
    b.keyframes={f['id']:f for f in frames[:109]}
    pool=b._entity_evidence()
    truth=json.loads((run/'probe-keyframe-truth.json').read_bytes())['frames']
    judge=ObjectTruth.from_sdf(run/'world/crossmaps_lab.sdf',physical_surfaces=True)
    rows=[('rover_a','57','Cleaner crate owner',1),('rover_a','51','Competing owner',2),('rover_b','60','Peer crate owner',1)]
    colors=[(160,160,160),(175,245,65),(45,140,255)]
    canvas=np.full((378,3*450+16,3),(28,22,18),np.uint8)
    def caption(s,x,y,size,color=(244,238,233)):
        cv2.putText(canvas,s,(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    caption('Why two local IDs competed for one shared crate',12,26,.75)
    for i,(robot,local,detail,highlight) in enumerate(rows):
        owner=next(e for e in pool.values() if e['robot_id']==robot and e['local_id']==local)
        candidates=[]
        for fid in owner['frames']:
            f=b.keyframes[fid]
            pts=np.concatenate([s['points_camera'] for s in f['surfaces'] if s['entity_id']==local])
            labels=judge.label(f['depth'],f['K'],np.asarray(truth[fid]['T_world_camera']),stride=POLICY['stride'])
            cls=[]
            for p in pts:
                v=surface_votes(p[None],f['depth'],f['K'],labels,judge.instances,POLICY['stride'])
                name=next(iter(v),'')
                cls.append(1 if name=='tile_atrium/potting_crate' else 2 if name.startswith('tile_atrium/terracotta_') else 0)
            candidates.append((cls.count(highlight),fid,f,pts,cls))
        _,fid,f,pts,cls=max(candidates,key=lambda x:(x[0],x[1]))
        im=f['rgb'].copy()
        h,w=im.shape[:2];hp=pts@f['K'].T
        uv=np.rint(hp[:,:2]/hp[:,2:]).astype(int)
        ok=(hp[:,2]>0)&(uv[:,0]>=0)&(uv[:,0]<w)&(uv[:,1]>=0)&(uv[:,1]<h)
        visible=uv[ok]
        low=visible.min(axis=0);high=visible.max(axis=0)
        width=min(w,max(.58*w,(high[0]-low[0])*1.15,(high[1]-low[1])*1.15*16/9))
        height=min(h,width*9/16);center=(low+high)*.5
        x,y=np.clip(center-[width/2,height/2],[0,0],[w-width,h-height]).astype(int)
        cw,ch=int(width),int(height)
        pic=cv2.resize(im[y:y+ch,x:x+cw],(442,248),interpolation=cv2.INTER_AREA)
        for idx in sorted(np.flatnonzero(ok),key=lambda j:cls[j]):
            px=tuple(np.rint((uv[idx]-[x,y])*[442/cw,248/ch]).astype(int))
            cv2.circle(pic,px,3,(29,24,20),-1,cv2.LINE_AA);cv2.circle(pic,px,2,colors[cls[idx]],-1,cv2.LINE_AA)
        sx=12+i*450;canvas[72:320,sx:sx+442]=pic
        caption(f'Rover {robot[-1].upper()} / E{local}: {detail}',sx,58,.51)
        caption(f'Capture {capture_index[fid]}   |   {cls.count(1)} crate, {cls.count(2)} pot samples',sx,342,.48)
    caption('Measured points: light green = crate, orange = neighboring pot, gray = other or ungraded. Selected example views.',12,369,.48)
    return canvas


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);p.add_argument('output',type=Path)
    args=p.parse_args()
    img=render(args.run)
    ok,data=cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,90])
    if not ok:raise RuntimeError('Image encoding failed')
    with args.output.open('xb') as out:out.write(data.tobytes())

"""Does a compact RGB-D silhouette even exist for the pot-like touching objects?

Score only after computing candidates for the entire image without names, GT,
object locations, or another rover. Never change recorded ownership. Both
the unranked hypothesis-set bound and the affordable top eight are reported.
"""
from collections import Counter,defaultdict
import argparse,json,math
from pathlib import Path
import cv2,numpy as np
from replay_part_links import load_inputs
from object_truth import ObjectTruth


def candidates(bgr,depth,step=4):
    z=depth[::step,::step];h,w=z.shape;valid=np.isfinite(z)&(z>.18)&(z<7.)
    lab=cv2.cvtColor(np.ascontiguousarray(bgr[::step,::step]),cv2.COLOR_BGR2LAB).astype(float)
    kernel=np.ones((3,3),np.uint8);prepared=[]
    def gradients(a,b):
        return valid[a]&valid[b],np.linalg.norm(lab[a]-lab[b],axis=-1),np.abs(z[a]-z[b])/(.42+np.minimum(z[a],z[b]))
    horiz=gradients(np.s_[:,:-1],np.s_[:,1:]);vert=gradients(np.s_[:-1,:],np.s_[1:,:])
    for c,d in [(10,.010),(18,.018),(30,.027)]:
        lattice=np.zeros((2*h-1,2*w-1),np.uint8);lattice[::2,::2]=valid
        for sl,(v,color,dz) in ((np.s_[::2,1::2],horiz),(np.s_[1::2,::2],vert)):
            lattice[sl]=v&(color<c)&(dz<d)
        _,g,stats,_=cv2.connectedComponentsWithStats(lattice,connectivity=4)
        labids=g[::2,::2];counts=np.bincount(labids.ravel(),minlength=len(stats))
        for rid in np.flatnonzero((counts>=12)&(counts<=.09*z.size)):
            if not rid:continue
            x,y,ww,hh=stats[rid,:4]
            x0=max(0,x//2-2);y0=max(0,y//2-2)
            x1=min(w,(x+ww)//2+3);y1=min(h,(y+hh)//2+3)
            p=labids[y0:y1,x0:x1]==rid
            if min(y1-y0,x1-x0)<6 or p.mean()<.18:continue
            rim=p&~cv2.erode(p.astype('u1'),kernel,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            local=z[y0:y1,x0:x1];bg=np.where(np.isfinite(local)&~p,local,0.)
            front=rim&(cv2.dilate(bg,np.ones((5,5),np.uint8))>local+.045)
            ratio=front.sum()/max(1,rim.sum())
            if ratio<.12:continue
            area=p.sum()
            quality=.50*min(.8,ratio)+.30*min(1.,p.mean()/.65)+.20*min(1.,area/90)
            prepared.append((quality,rid,x0,y0,x1,y1,p))
    chosen=[]
    for s,rid,x,y,r,b,p in sorted(prepared,key=lambda a:(-a[0],a[3],a[2],a[1])):
        flat=(np.flatnonzero(p)//(r-x)+y)*w+(np.flatnonzero(p)%(r-x)+x)
        if any(np.intersect1d(other,flat,assume_unique=True).size>.72*min(other.size,flat.size) for other in chosen):continue
        chosen.append(flat)
    return chosen


def audit(run):
    _,frames,_=load_inputs(run);pred={f['id']:candidates(f['rgb'],f['depth']) for f in frames}
    truth=json.loads((run/'probe-keyframe-truth.json').read_bytes())['frames'];gt=ObjectTruth.from_sdf(run/'world'/'crossmaps_lab.sdf',physical_surfaces=True)
    out=defaultdict(lambda:defaultdict(list));coverage=defaultdict(Counter)
    for f in frames:
        pools=pred[f['id']];labels=gt.label(f['depth'],f['K'],np.asarray(truth[f['id']]['T_world_camera']),stride=4).ravel()
        tc=Counter(labels);inter=[Counter(labels[p]) for p in pools]
        for label,area in tc.items():
            if label<=0 or area<max(12,labels.size*.00075):continue
            name=gt.instances[int(label)]
            if name.startswith('architecture/'):continue
            ious=[q[label]/max(1,area+len(p)-q[-1]-q[label]) for p,q in zip(pools,inter)]
            a,b=max(ious[:8],default=0.),max(ious,default=0.)
            rob=f['robot_id'];out[name][rob].append((a,b))
            coverage[rob].update(visible=1,top_8=int(a>=.5),all=int(b>=.5))
    def summary(v):
        return {r:dict(visible=len(rows),top_8=sum(a>=.5 for a,_ in rows),all=sum(b>=.5 for _,b in rows),
                median_best_iou=round(float(np.median([b for _,b in rows])),3)) for r,rows in v.items()}
    return dict(run=run.name,captures=len(frames),avg_candidates=float(np.mean([len(v) for v in pred.values()])),
            named_furnishing_views=coverage,targets={name:summary(v) for name,v in out.items() if name.startswith('tile_atrium/terracotta_')})

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path);print(json.dumps(audit(p.parse_args().run.resolve()),indent=2))

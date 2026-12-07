"""Exploratory pre-ID discovery arm: bounded current RGB-D regions witnessed in the prior view.

The wide proposal bank is the existing offline maze probe. This experiment
doesn't invent new pixels, descriptors or entity IDs and never reads ground
truth. Only a few fresh, independently extracted masks may reach the mapper;
the warp is a candidate filter, not evidence for a cross-rover link.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'crossmaps_dino_experimental'))
from collab_frame_warp import warp_labels
from replay_dense_observations import predict


class RepeatableDetails:
    def __init__(self):
        self.previous=None

    def select(self, bgr, depth, K, T, stamp, native, *, budget=3):
        if not 1<=budget<=6: raise ValueError('Invalid discovery budget')
        broad,scores,_=predict(bgr,depth)
        z=depth[::4,::4]; k=np.array(K,float); k[:2]/=4
        if native.dtype!=bool or native.shape[1:]!=z.shape: raise ValueError('Expected stride-4 proposals')
        area=np.count_nonzero(native,axis=(1,2))
        ker=np.ones((3,3),np.uint8)
        zp=np.where(np.isfinite(z)&(z>0),z,0).astype(np.float32)
        far=cv2.dilate(zp,ker)>z+np.maximum(.025,.01*z)
        options=[]
        for i,m in enumerate(broad):
            y,x=np.nonzero(m); n=len(x)
            if not 16<=n<=.12*z.size:continue
            d=z[y,x]; good=np.isfinite(d)&(d>.1)
            if good.sum()<.8*n:continue
            x,y,d=x[good],y[good],d[good]
            pts=np.stack(((x-k[0,2])*d/k[0,0],(y-k[1,2])*d/k[1,1],d),axis=1)
            span=np.ptp(np.percentile(pts,[5,95],axis=0),axis=0)
            if not .045<=np.linalg.norm(span)<=1.25:continue
            hits=native[:,y,x].sum(axis=1)
            if np.any(hits/np.maximum(1,n+area-hits)>=.48):continue
            if ((area>=.16*n)&(hits>=.80*area)&(area>0)).sum()>=2:continue
            rim=m & ~cv2.erode(m.astype(np.uint8),ker,borderType=cv2.BORDER_CONSTANT,borderValue=0).astype(bool)
            front=(rim & far).sum()/max(1,rim.sum())
            if front<.12:continue
            rank=.65*min(1,front/.65)+.35*float(scores[i])
            options.append((rank,i,n))
        # A mutually exclusive current bank: no nested alternative acts as a second witness.
        index=np.zeros(z.shape,np.int32); kept=[]
        for quality,i,n in sorted(options,key=lambda o:(-o[0],o[1])):
            m=broad[i]
            if np.any(index[m]>0) and np.count_nonzero(index[m])>.12*n:continue
            if any(np.count_nonzero(m & broad[j])>.20*other_n for _,j,other_n in kept):continue
            kept.append((quality,i,n)); index[m&(index==0)]=len(kept)
            if len(kept)>=20:break
        matches=[]
        if self.previous is not None:
            pz,pk,pt,ps,labels=self.previous
            if 0<stamp-ps<=1.25e9 and z.shape==pz.shape and np.allclose(k,pk):
                pred=warp_labels(labels,pz,pk,pt,z,k,T)
                totals=np.bincount(pred.ravel(),minlength=int(labels.max())+1)
                for quality,i,n in kept:
                    hits=np.bincount(pred[broad[i]],minlength=len(totals))
                    if len(hits)<=1:continue
                    winner=1+int(hits[1:].argmax()); h=int(hits[winner])
                    iou=h/max(1,n+int(totals[winner])-h)
                    if h<12 or iou<.50 or hits[1:].sum()-h>=max(3,.10*h):continue
                    matches.append((quality*iou,i,winner))
        self.previous=z.copy(),k,np.array(T,copy=True),stamp,index
        selected=[]; claimed=set()
        for _,i,id_ in sorted(matches,key=lambda m:(-m[0],m[1])):
            if id_ in claimed:continue
            claimed.add(id_); selected.append(broad[i])
            if len(selected)==budget:break
        return np.asarray(selected,dtype=bool).reshape((-1,*z.shape))


def export(clip,proposals,out):
    m=json.loads((clip/'manifest.json').read_bytes()); out.mkdir(exist_ok=False)
    stats=Counter(); ms=[]
    for r,rows in sorted(m['robots'].items()):
        (out/r).mkdir(); policy=RepeatableDetails()
        for row in rows:
            with np.load(clip/row['path'],allow_pickle=False) as a, np.load(proposals/row['path'],allow_pickle=False) as p:
                stamp=int(a['stamp_ns'])
                if stamp!=row['stamp_ns'] or int(p['stamp_ns'])!=stamp: raise ValueError('Source mismatch')
                native=np.unpackbits(p['bits'],axis=-1,count=int(p['width'])).astype(bool)
                bgr,z,K,T=a['bgr'],a['depth'],a['K'],a['T_local_camera']
                start=time.perf_counter(); additions=policy.select(bgr,z,K,T,stamp,native)
                ms.append(1000*(time.perf_counter()-start))
                bank=np.concatenate((native,additions))
                np.savez_compressed(out/row['path'],bits=np.packbits(bank,axis=-1),width=bank.shape[-1],
                                    step=4,n_esam=p['n_esam'],n_native=len(native),stamp_ns=stamp)
                stats.update(frames=1,added=len(additions))
    return dict(counts=stats,selection_ms_p50=float(np.median(ms)),selection_ms_p95=float(np.percentile(ms,95)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('clip',type=Path)
    p.add_argument('proposals',type=Path);p.add_argument('out',type=Path)
    a=p.parse_args(); print(json.dumps(export(a.clip,a.proposals,a.out),indent=2))

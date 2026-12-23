"""Plot a sealed split, on actual camera images, without changing any ID.

Usage: CLIP PRED_DIR UNCORRUPTED_PEER_PRED_DIR TARGET_REL NEW_PNG
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from peer_boundary_replay import read
from peer_boundary_output import _bank,_sealed


def panel(ax,clip,rel,masks,colors,title):
    with np.load(clip/rel,allow_pickle=False) as d:rgb=d['bgr'][:,:,::-1].copy()
    h,w=rgb.shape[:2];union=np.zeros((h,w),bool)
    for m,c in zip(masks,colors):
        area=cv2.resize(m.astype('uint8'),(w,h),interpolation=cv2.INTER_NEAREST).astype(bool)
        union|=area
        rgb[area]=np.rint(.55*rgb[area]+.45*np.asarray(c)).astype(np.uint8)
        edges,_=cv2.findContours(area.astype('uint8'),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(rgb,edges,-1,c,2,cv2.LINE_AA)
    y,x=np.nonzero(union)
    if not len(y):raise ValueError('No measured pixels')
    width=max(150,1.35*(x.max()-x.min()),1.35*(y.max()-y.min())*1.15)
    cx=np.mean([x.min(),x.max()]);cy=np.mean([y.min(),y.max()])
    ax.imshow(rgb);ax.set_xlim(max(-.5,cx-width/2),min(w-.5,cx+width/2))
    ax.set_ylim(min(h-.5,cy+width/2.3),max(-.5,cy-width/2.3))
    ax.set_title(title,fontsize=10);ax.set_axis_off()


def render(clip,pred,peer_pred,target,out):
    if out.exists():raise ValueError('Choose a new figure path')
    p=read(pred/'prediction.json');peer=read(peer_pred/'prediction.json')
    if (p['manifest_sha256']!=peer['manifest_sha256'] or peer['challenge']!='none' or
        peer['basis']!=p['basis'] or p['reference']!='peer'):raise ValueError('Mismatched reference bank')
    chosen=[r for r in p['applied'] if r['target']==target and r['kind']=='split']
    if len(chosen)!=1:raise ValueError('Expected a unique selected split in requested target capture')
    r=chosen[0];rel=r['reference'];sig=r['evidence_sha256']
    arts,_=_bank(_sealed(peer_pred/'targets',rel,peer['target_files'][rel]))
    with np.load(_sealed(pred/'masks',sig+'.npz',p['mask_files'][sig]),allow_pickle=False) as d:
        before,sides=d['before'],d['sides']
    cyan,gold=(0,234,217),(255,179,35)
    fig,axes=plt.subplots(1,3,figsize=(10,3.8))
    fig.subplots_adjust(left=.015,right=.985,wspace=.04,bottom=.15,top=.81)
    prefix='Controlled fault' if p['challenge']!='none' else 'Natural observation'
    fig.suptitle(prefix+': cross-rover boundary repair',fontsize=14)
    panel(axes[0],clip,target,before,[(255,92,120)],'Receiver · one proposed region')
    panel(axes[1],clip,rel,[arts[k] for k in r['peer_keys']],[cyan,gold],'Peer · two measured parts')
    panel(axes[2],clip,target,sides,[cyan,gold],'Receiver · confirmed split')
    fig.text(.5,.065,'Cyan and gold are corresponding measured patches, not newly published shared IDs. Uncolored support is not reassigned.',
        ha='center',fontsize=8)
    fig.savefig(out,dpi=130);plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('clip','pred','peer_pred','target','out'):p.add_argument(a,type=str if a=='target' else Path)
    render(**vars(p.parse_args()))

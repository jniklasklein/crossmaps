"""Render two audited dev examples from actual retained RGB, not the Gazebo model."""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from score_entities import APP


def font(px,bold=False):
    for name in (('/System/Library/Fonts/Supplemental/Arial Bold.ttf' if bold else
                  '/System/Library/Fonts/Supplemental/Arial.ttf'),
                 ('DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf')):
        try:return ImageFont.truetype(name,px)
        except OSError:pass
    return ImageFont.load_default()


def common_pair(left,right,cache,robot):
    def witnesses(p):
        row=next(m for m in p['members'] if m['robot_id']==robot)
        return {w['frame_id']:int(w['obs_id']) for w in row['witnesses']}
    a,b=witnesses(left),witnesses(right)
    best=None
    for fid in sorted(set(a)&set(b)):
        with np.load(cache/(fid+'.npz'),allow_pickle=False) as z:
            masks=z['masks'][[a[fid],b[fid]]]
        area=masks.sum(axis=(1,2))
        if np.min(area)<8:continue
        # Prefer nearby, disjoint, legible masks; never synthesize a view.
        y,x=np.where(np.any(masks,axis=0))
        legibility=np.sqrt(np.min(area))*np.sqrt(np.count_nonzero(masks.any(0))/(np.ptp(y)+1)/(np.ptp(x)+1))
        overlap=np.sum(masks.all(0))/max(1,np.min(area))
        clipped=x.min()<2 or y.min()<2 or x.max()>masks.shape[2]-3 or y.max()>masks.shape[1]-3
        priority=float(legibility*(1-overlap)**2*(np.min(area)/np.max(area))**.35*(.35 if clipped else 1.))
        if best is None or priority>best[0]:best=(priority,fid,masks,[a[fid],b[fid]])
    return best


def select(edges,truth,cache,mode):
    best=None
    for p,q in itertools.combinations(edges,2):
        x,y=truth[p['id']]['truth'][0],truth[q['id']]['truth'][0]
        if mode=='books':
            if not all('/book_' in k for k in (x,y)):continue
            a,i=x.rsplit('_',1);b,j=y.rsplit('_',1)
            if a!=b or abs(int(i)-int(j))!=1:continue
        elif x!='pump_gallery/toolbox' or y!=x:continue
        pair=[common_pair(p,q,cache,r) for r in ('rover_a','rover_b')]
        if not all(s is not None for s in pair):continue
        priority=min(s[0] for s in pair)
        if best is None or priority>best[0]:best=(priority,[p,q],[x,y],pair)
    if best is None:raise ValueError('Chosen recording does not contain these co-visible confirmed examples')
    return best


COLORS=[(0,252,227),(255,98,239)]


def render_crop(evidence,view,width,height):
    _,fid,masks,_=view
    with np.load(evidence/('frame-'+fid+'.npz'),allow_pickle=False) as z:bgr=z['rgb']
    H,W=bgr.shape[:2]
    # Native quarter-resolution masks are visualized as occupied sample cells.
    masks=np.repeat(np.repeat(masks,4,axis=1),4,axis=2)[:,:H,:W]
    yy,xx=np.where(np.any(masks,axis=0))
    desired=max((np.ptp(xx)+1)*1.60,(np.ptp(yy)+1)*1.45*width/height,115)
    cw=min(W,round(desired));ch=min(H,round(desired*height/width))
    x=int(np.clip((xx.min()+xx.max()-cw)/2,0,W-cw))
    y=int(np.clip((yy.min()+yy.max()-ch)/2,0,H-ch))
    rgb=cv2.cvtColor(bgr[y:y+ch,x:x+cw],cv2.COLOR_BGR2RGB)
    out=cv2.resize(rgb,(width,height),interpolation=cv2.INTER_LINEAR)
    for mask,color in zip(masks,COLORS):
        raw=cv2.resize(mask[y:y+ch,x:x+cw].astype('uint8'),(width,height),interpolation=cv2.INTER_NEAREST)
        cnt,_=cv2.findContours(raw,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out,cnt,-1,(18,25,30),3,cv2.LINE_AA)
        cv2.drawContours(out,cnt,-1,color,2,cv2.LINE_AA)
    return Image.fromarray(out)


def render(run,cache,pred,score,out):
    raw=json.loads(pred.read_bytes());scores=json.loads(score.read_bytes())
    if not raw['run_id']==scores['run_id']==run.name:raise ValueError('Run mismatch')
    results=scores['trials'][pred.name]['confirmed']['links']
    truth={r['id']:r for r in results if r['outcome']=='correct' and not r['neighbor_spill'] and not r['conflicting_objects']}
    edges=[p for p in raw['predictions'] if p['state']=='confirmed' and p['id'] in truth]
    evidence=APP/'.runtime'/'collaboration'/('benchmark-'+run.name)/'evidence'
    img=Image.new('RGB',(794,570),(19,27,34));d=ImageDraw.Draw(img)
    d.text((18,12),'Shared object evidence',font=font(24,True),fill='white')
    d.text((18,47),'Rover A',font=font(16,True),fill='#cedae2')
    d.text((404,47),'Rover B',font=font(16,True),fill='#cedae2')
    for mode,y,title,subtitle in [('books',77,'A   Two adjacent books, two shared IDs',
                                  'Each outline follows a different book across the two camera views.'),
                                 ('toolbox',324,'B   One toolbox, two shared IDs',
                                  'Each outline follows a part of the toolbox. Both links are correct; the object is counted twice.')]:
        _,links,labels,views=select(edges,truth,cache/run.name,mode)
        d.text((18,y),title,font=font(17,True),fill='white')
        for i,v in enumerate(views):
            img.paste(render_crop(evidence,v,373,167),(18+386*i,y+27))
        d.text((18,y+201),subtitle,font=font(13),fill='#d4dee5')
        print(mode,labels,[p['id'] for p in links], [(v[1],v[3]) for v in views])
    img.save(out,quality=90,optimize=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('run',type=Path)
    p.add_argument('--cache-root',type=Path,default=Path('/private/tmp/crossmaps-dense-observations-v1'))
    p.add_argument('--predictions',type=Path,required=True);p.add_argument('--score',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();render(a.run,a.cache_root,a.predictions,a.score,a.out)

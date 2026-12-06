"""Draw only the measured overlapping samples in a supported patch certificate."""
import argparse
from pathlib import Path
import cv2
import numpy as np
from replay_patch_edges import load_inputs, compare_arms, patch_edges, certificate_rays


def render(folder,sid_a,sid_b):
    b,frames,ids=load_inputs(folder); by_id={f['id']:f for f in frames}
    graph=compare_arms(b,frames,ids,folder.name,('anchor',))['anchor']['snapshot']
    candidates=patch_edges(graph['entity_links'],by_id)
    [e]=[edge for edge in candidates if edge['state']=='supported' and
         [p[2] for p in edge['endpoints']]==[sid_a,sid_b]]
    sheet=[]
    for i,w in enumerate(e['certificate'],1):
        row=[]
        for (f,points),sid in zip(certificate_rays(w,by_id,b),w['local_ids']):
            im=cv2.resize(f['rgb'],(640,360),interpolation=cv2.INTER_AREA)
            uv=(points@f['K'].T)
            xy=np.rint((uv[:,:2]/uv[:,2:])*[640/f['rgb'].shape[1],360/f['rgb'].shape[0]]).astype(int)
            for x,y in xy:
                cv2.circle(im,(x,y),3,(24,24,24),-1,cv2.LINE_AA)
                cv2.circle(im,(x,y),2,(31,229,253),-1,cv2.LINE_AA)
            card=np.zeros((395,640,3),np.uint8);card[35:]=im
            text=f"Pair {i}  |  {f['robot_id']} frame {f['seq']}  |  raw segment {sid}  |  {len(xy)} contacts"
            cv2.putText(card,text,(9,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(235,235,235),1,cv2.LINE_AA)
            row.append(card)
        sheet.append(np.hstack(row))
    return np.vstack(sheet)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('folder',type=Path);p.add_argument('left_segment');p.add_argument('right_segment');p.add_argument('output',type=Path)
    a=p.parse_args()
    ok, jpg=cv2.imencode('.jpg',render(a.folder,a.left_segment,a.right_segment),[cv2.IMWRITE_JPEG_QUALITY,88])
    if not ok:raise ValueError('Could not produce contact sheet')
    with a.output.open('xb') as f:f.write(jpg.tobytes())

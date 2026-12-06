"""Bounded image-only point prompts for compact regions missed by a SAM grid."""
import cv2
import numpy as np


def detail_prompts(rgb, grid, budget=12):
    """Propose interior points, *not masks*, for confidently bounded regions.

    Grid already covers large regions well. On small/narrow items, however,
    its nearest point can be on the background. Use boundaries in luminance
    AND chroma (optionally same-luminance colors); no class names, truth,
    camera pose or simulator-specific information enters the predictor.
    """
    budget = min(max(0, int(budget)), 24)
    if not budget:
        return np.empty((0,2),np.float32)
    h,w = rgb.shape[:2]
    budget=min(12,max(0,int(budget)))
    if not budget or min(h,w)<6:
        return np.empty((0,2),dtype=np.float32)
    factor=min(1.,384/max(w,h))
    sh,sw = max(1,round(h*factor)),max(1,round(w*factor))
    image = cv2.resize(rgb,(sw,sh),interpolation=cv2.INTER_AREA)
    scale = np.array([sw/w, sh/h])
    nodes = np.asarray(grid,dtype=float).reshape(-1,2) * scale
    lab = cv2.cvtColor(cv2.GaussianBlur(image,(3,3),0),cv2.COLOR_RGB2LAB)
    edges = np.zeros((sh,sw),np.uint8)
    for i,(lo,hi) in enumerate(((22,62),(12,32),(12,32))):
        edges |= cv2.Canny(lab[:,:,i],lo,hi)
    edges = cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    # No more than 128 contour distance transforms on a highly textured frame.
    contours=sorted(contours,key=cv2.contourArea,reverse=True)
    eligible=0
    for c in contours:
        area=cv2.contourArea(c)
        if area < max(12,sw*sh*.00055):
            break
        if area > sw*sh*.12:
            continue
        x,y,cw,ch=cv2.boundingRect(c)
        if (min(cw,ch)<4 or cw>7*ch or ch>7*cw or area<cw*ch*.32):
            continue
        local=(nodes-[x,y]).round().astype(int)
        local=local[(local[:,0]>=0)&(local[:,0]<cw)&(local[:,1]>=0)&(local[:,1]<ch)]
        mask=np.zeros((ch+2,cw+2),np.uint8)
        cv2.drawContours(mask,[c-[x-1,y-1]],-1,255,cv2.FILLED)
        if len(local) and mask[local[:,1]+1,local[:,0]+1].any():
            continue
        eligible+=1
        if eligible>128:
            break
        dist=cv2.distanceTransform(mask,cv2.DIST_L2,3)
        row,col=np.unravel_index(np.argmax(dist),dist.shape)
        radius=float(dist[row,col])
        if radius<2:
            continue
        px,py=col+x-1,row+y-1
        candidates.append((radius*np.sqrt(area/(cw*ch)),int(px),int(py)))
    kept=[]
    for _,px,py in sorted(candidates,key=lambda e:(-e[0],e[2],e[1])):
        if any((px-qx)**2+(py-qy)**2<36 for qx,qy in kept):
            continue
        kept.append((px,py))
        if len(kept)==budget:
            break
    return (np.asarray(kept,np.float32).reshape(-1,2)/scale).astype(np.float32)

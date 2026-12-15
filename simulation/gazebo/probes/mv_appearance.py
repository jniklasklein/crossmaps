"""E13: optional multi-view DINO witness for frozen structural landmark matches.

No references, no feedback to ranking or pose fitting. The sidecar follows the
existing structural object order and counts the bytes sent for *all* landmarks,
including those that never become candidate matches.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

import numpy as np

import mv_roman_graph as graph
from mv_roman_replay import caps
from s3e_replay import ev, load


HEADER = struct.Struct('<4sHH')
ROW = struct.Struct('<HH')
DIM = 384
THRESHOLD = .8


def unit(v):
    size = np.linalg.norm(v)
    return v/size if np.isfinite(size) and size>1e-8 else None


def witness(frame,center,width):
    """Use only the measured part of the upright in this frame.

    A landmark owns a mask only if at least half the mask points lie on
    its support, with a ten-centimetre allowance for stereo noise.
    """
    T = frame['T_local_camera']
    candidates = []
    for surface in frame['surfaces']:
        xyz = surface['points_camera']
        desc = surface['dino']
        if (xyz is None or desc is None or surface.get('recognition_only')
                or len(xyz)<3 or not np.isfinite(xyz).all()):
            continue
        p = xyz@T[:3,:3].T
        radius = np.linalg.norm(p[:,:2]+T[:2,3]-center,axis=1)
        support = np.count_nonzero((radius<=.10+.5*width)&(p[:,2]>-.16)&(p[:,2]<1.5))
        v = unit(desc)
        if support>=3 and support*2>=len(p) and v is not None:
            candidates.append(support*v)
    return unit(np.sum(candidates,axis=0)) if candidates else None


def encode(frames,objects):
    """One unit descriptor per visible landmark, equally weighted by capture."""
    parts = []
    for j,obj in enumerate(objects):
        views = []
        if len(set(obj['ids']))!=len(obj['ids']):
            raise ValueError('Repeated contributing frame')
        for idx,xy in zip(obj['ids'],obj['cloud'],strict=True):
            v = witness(frames[idx],xy,obj['width'])
            if v is not None:
                views.append(v)
        if views and (v:=unit(np.sum(views,axis=0))) is not None:
            if v.shape!=(DIM,):
                raise ValueError('Expected DINO ViT-S vector')
            parts.append(ROW.pack(j,len(views))+v.astype('<f2').tobytes())
    return HEADER.pack(b'DN13',len(objects),len(parts))+b''.join(parts)


def decode(payload,objects):
    if len(payload)<HEADER.size:
        raise ValueError('Truncated header')
    magic,n,count = HEADER.unpack_from(payload)
    stride = ROW.size+2*DIM
    if (magic!=b'DN13' or n!=len(objects) or count>n or
            len(payload)!=HEADER.size+count*stride):
        raise ValueError('Invalid feature sidecar')
    desc = np.zeros((n,DIM),float)
    views = np.zeros(n,int)
    for offset in range(HEADER.size,len(payload),stride):
        idx,num = ROW.unpack_from(payload,offset)
        if idx>=n or views[idx] or not 1<=num<=len(objects[idx]['ids']):
            raise ValueError('Bad witness index or support')
        v = unit(np.frombuffer(payload,'<f2',DIM,offset+ROW.size).astype(float))
        if v is None:
            raise ValueError('Invalid descriptor')
        views[idx],desc[idx] = num,v
    return views,desc


def comparison(agents,best,rival,minimum):
    (na,a),(nb,b) = agents
    similarity = a@b.T
    valid = (na[:,None]>=minimum)&(nb[None,:]>=minimum)

    def stats(pairs):
        values = [float(similarity[i,j]) for i,j in sorted(pairs) if valid[i,j]]
        return dict(total=len(pairs),scored=len(values),passing=sum(v>=THRESHOLD for v in values),
                    median=float(np.median(values)) if values else None)

    chosen,other = set(best),set(rival)
    all_pairs = set(np.ndindex(similarity.shape))
    return dict(best=stats(chosen),rival=stats(other),shared=stats(chosen&other),
                best_only=stats(chosen-other),rival_only=stats(other-chosen),
                remainder=stats(all_pairs-chosen-other),
                best_scores=[dict(pair=[i,j],value=float(similarity[i,j]) if valid[i,j] else None)
                             for i,j in best])


def evaluate(sides,cap):
    packets = [graph.packet(graph.summarize(f)) for f in sides]
    summaries = [graph.decode(p) for p in packets]
    objects = [s['objects'] for s in summaries]
    # The geometry winner and competing mode are sealed before using appearance.
    mode = graph.proposal(*objects)
    if not mode['accepted'] or mode['rival'] is None:
        raise ValueError('Expected a structural proposal with a rival')
    extra = [encode(f,g) for f,g in zip(sides,objects)]
    total = sum(map(len,packets+extra))
    if total>cap:
        return dict(skipped='budget',cap=cap,bytes_required=total)
    vectors = [decode(p,g) for p,g in zip(extra,objects)]
    return dict(cap=cap,bytes=total,structural_bytes=sum(map(len,packets)),
                sidecar_bytes=list(map(len,extra)),threshold=THRESHOLD,
                tracks=[len(g) for g in objects],support=[v[0].tolist() for v in vectors],
                best=mode['best']['pairs'],rival=mode['rival']['pairs'],
                **{name:comparison(vectors,mode['best']['pairs'],mode['rival']['pairs'],n)
                   for name,n in [('available',1),('multi_view',2)]})


def run(folder,out):
    if out.exists():
        raise FileExistsError(out)
    frames = load(folder)
    sides = [[f for f in frames if f['robot_id']==r] for r in sorted({f['robot_id'] for f in frames})]
    if len(sides)!=2:
        raise ValueError('Requires two camera streams')
    result = evaluate(sides,caps(frames)['cold']['bytes'])
    h = sha256()
    for f in frames:
        h.update((f['id']+f['input_sha256']+f['feature_sha256']).encode())
    result.update(inputs_sha256=h.hexdigest(),feature_space=frames[0]['feature_space_id'])
    with out.open('x') as stream:
        json.dump(ev.plain(result),stream,indent=2,allow_nan=False)
        stream.write('\n')
    print(ev.plain(result))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))

"""E14: test horizontal alignment of local ground textures after upright fitting."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import zlib

import cv2
import numpy as np
from dense_upright import blind, graph, report, e9, ev, ROOT
from scipy.spatial.transform import Rotation

CELL = .02
HALF = 260
SEARCH = 14


def tile(frames,key):
    anchor = next(f for f in frames if f['id']==key)
    centre = anchor['T_local_camera'][:2,3]
    side = HALF*2
    v,u = np.mgrid[-HALF:HALF,-HALF:HALF]
    grid = np.column_stack((u.ravel()*CELL+centre[0],v.ravel()*CELL+centre[1],np.zeros(side**2)))
    total = np.zeros(side**2)
    weights = np.zeros_like(total)
    P = None
    for f in frames:
        T = f['T_local_camera']
        if np.linalg.norm(T[:2,3]-centre)>5.:
            continue
        plane = graph.sidewalk(f)
        if not plane:
            continue
        pose = graph.leveled(dict(T=T,plane=plane))
        if f['id']==key:
            P = pose.copy()
            P[:2,3] -= centre
        optical = (grid-pose[:3,3])@pose[:3,:3]
        ix = np.flatnonzero((optical[:,2]>.35)&(optical[:,2]<2.8))
        pixel = optical[ix]@f['K'].T
        x,y = np.rint(pixel[:,:2]/pixel[:,2:]).astype(int).T
        h,w = f['depth'].shape
        ok = (x>=0)&(x<w)&(y>=0)&(y<h)
        ix,x,y = ix[ok], x[ok],y[ok]
        z = optical[ix,2]
        dz = np.abs(f['depth'][y,x]-z)
        good = dz<.06+.05*z
        light = cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2GRAY).astype(np.float32)
        filtered = light-cv2.GaussianBlur(light,(0,0),6.)
        weight = good/z**2
        total[ix] += filtered[y,x]*weight
        weights[ix] += weight
    if P is None:
        raise ValueError('Missing anchor plane')
    im = np.rint(np.clip(total*4/np.maximum(weights,1e-8),-127,127)).astype(np.int8)
    return im.reshape(side,side),P


def correlation(a,b,initial):
    origin = np.array([HALF,HALF])
    R = initial[:2,:2]
    shift = origin-R@origin+initial[:2,3]/CELL
    u = cv2.warpAffine(a.astype('f'),np.c_[R,shift],(2*HALF,2*HALF))
    p = cv2.copyMakeBorder(b.astype('f'),SEARCH,SEARCH,SEARCH,SEARCH,cv2.BORDER_CONSTANT)
    return cv2.matchTemplate(p,u,cv2.TM_CCORR_NORMED)


def peak(field):
    if not np.all(np.isfinite(field)) or field.max() <= field.min():
        return 0.,0.,np.zeros(2)
    _,best,_,index = cv2.minMaxLoc(field)
    dx,dy = index
    other = field.copy()
    other[max(0,dy-2):dy+3,max(0,dx-2):dx+3] = -1.
    runner = float(other.max())
    delta = (np.array(index)-SEARCH)*CELL
    return best,runner,delta


def register(field,initial):
    best,runner,delta = peak(field)
    good = best>=.08 and best-runner>.01 and np.linalg.norm(delta)<SEARCH*CELL
    pose = initial.copy()
    if good:
        pose[:2,3] += delta
    return pose,dict(best=best,runner=runner,delta=delta,ok=bool(good))


def consensus(fields):
    """Robust translation votes in one receiver map, never camera coordinates."""
    votes = [d for best,runner,d in map(peak,fields) if best>runner and best>0]
    if len(votes)<3:
        return np.zeros(2)
    return np.median(votes,axis=0)


def run(folder,out):
    if out.exists():
        raise FileExistsError(out)
    frozen = json.loads((ROOT/'roman-dense.json').read_bytes())
    if ev.sha(folder/'adapter.json') != frozen['adapter']:
        raise ValueError('Different captures')
    frames = e9.load(folder,features=False)
    result = blind(frames,frozen['budgets']['cold']['bytes'])
    if [r['ids'] for r in result['rows']]!=[r['ids'] for r in frozen['result']['estimates']]:
        raise ValueError('Different anchors')
    left,right = result['tilt']
    bank = {}
    actors = sorted(set(f['robot_id'] for f in frames))
    for j,actor in enumerate(actors):
        stream = [f for f in frames if f['robot_id']==actor]
        for key in sorted({r['ids'][j] for r in result['rows']}):
            image,P = tile(stream,key)
            if j==0:
                data = zlib.compress(image.tobytes()+P.astype('<f8').tobytes(),1)
                result['bytes'] += 4+len(data)
                if result['bytes']>result['cap']:
                    raise ValueError('Over budget')
                raw = zlib.decompress(data)
                image = np.frombuffer(raw,np.int8,count=image.size).reshape(image.shape)
                P = np.frombuffer(raw,'<f8',offset=image.size).reshape(4,4)
            bank[key] = image,P
    fields = []
    for row in result['rows']:
        (a,p),(b,q) = [bank[k] for k in row['ids']]
        initial = q@row['upright']@np.linalg.inv(p)
        field = correlation(a,b,initial)
        fields.append(field)
        G,stats = register(field,initial)
        row['ground'] = np.linalg.inv(q)@G@p
        row['texture'] = stats
        row['ground_level'] = right@row['ground']@np.linalg.inv(left)
    # One shared map correction: require support from multiple neighbourhoods.
    pooled = np.mean(fields,axis=0)
    for name,F in [('joint',pooled),('robust',np.median(fields,axis=0))]:
        best,runner,delta = peak(F)
        result[name] = dict(best=best,runner=runner,delta=delta)
        print(name,result[name])
        for row in result['rows']:
            (a,p),(b,q) = [bank[k] for k in row['ids']]
            G = q@row['upright']@np.linalg.inv(p)
            G[:2,3] += delta
            row[name] = np.linalg.inv(q)@G@p
            row[name+'_level'] = right@row[name]@np.linalg.inv(left)
    result['vote'] = consensus(fields)
    mount = np.eye(4)
    mount[:3,:3] = Rotation.from_matrix([left[:3,:3],right[:3,:3]]).mean().as_matrix()
    poses = {f['id']:f['T_local_camera'][:2,3] for f in frames}
    for row in result['rows']:
        (a,p),(b,q) = [bank[k] for k in row['ids']]
        # Remove every pair sharing either anchor, including duplicated anchors.
        keep = [j for j,other in enumerate(result['rows']) if not set(row['ids'])&set(other['ids'])]
        row['others'] = keep
        row['other_shift'] = consensus([fields[j] for j in keep])
        # Exclude overlapping ground tile source windows (camera search radius 5 m).
        far = [j for j in keep if all(np.linalg.norm(poses[k]-poses[l])>10.
               for k,l in zip(row['ids'],result['rows'][j]['ids']))]
        row['far'] = far
        if not far:
            raise ValueError('No disjoint windows for shift diagnostic')
        for name,delta in [('vote',result['vote']),('leave',row['other_shift']),
                           ('disjoint',consensus([fields[j] for j in far])),
                           ('blend',.5*result['joint']['delta'])]:
            G = q@row['upright']@np.linalg.inv(p)
            G[:2,3] += delta
            row[name] = np.linalg.inv(q)@G@p
            row[name+'_level'] = right@row[name]@np.linalg.inv(left)
            row[name+'_shared'] = mount@row[name]@np.linalg.inv(mount)
    result['sha256'] = sha256(json.dumps(ev.plain(result),sort_keys=True,allow_nan=False).encode()).hexdigest()
    result['scores'] = {}
    labels = json.loads((folder/'reference.json').read_bytes())
    for arm in ('ground','ground_level','joint','joint_level','robust','robust_level',
                'vote','vote_level','leave','leave_level','blend','blend_level',
                'disjoint','disjoint_level','vote_shared','leave_shared','disjoint_shared'):
        score = report(result['rows'],labels,arm)
        result['scores'][arm] = score
        print(arm,score.get('rmse'),score.get('passed'))
    with out.open('x') as stream:
        json.dump(ev.plain(result),stream,indent=2,allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('out',type=Path)
    run(**vars(parser.parse_args()))

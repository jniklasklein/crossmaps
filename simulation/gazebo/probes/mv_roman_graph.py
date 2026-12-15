"""E13: a blind proposal from a graph of multi-view vertical street objects.

Both sides send one self-contained object packet. Positions and normals come
only from RGB-D and local VIO; references are used by mv_roman_score only.
This is a coarse registration hypothesis, NOT a CrossMaps confirmation.
"""
import json
import zlib

import numpy as np
from scipy.spatial.transform import Rotation

from mv_roman_landmarks import clusters, fit, hypotheses


def sidewalk(frame):
    """Robust local plane around the foot of a nearby camera; fail closed."""
    K = frame['K']
    T = frame['T_local_camera']
    depth = frame['depth']
    z = depth[::4,::4]
    y,x = np.nonzero((z>.3)&(z<3.))
    rays = np.c_[4*x,4*y,np.ones(len(x))]@np.linalg.inv(K).T
    p = (rays*z[y,x,None])@T[:3,:3].T
    # Ground near the camera, not an arbitrary tabletop or kerb.
    p = p[(p[:,2]<-.15)&(p[:,2]>-.80)&(np.linalg.norm(p[:,:2],axis=1)<2.5)]
    if len(p)<100:
        return None
    mask = np.ones(len(p),bool)
    for radius in (.07,.04,.025,.02):
        if mask.sum()<100 or mask.mean()<.4:
            return None
        c = p[mask].mean(0)
        normal = np.linalg.eigh(np.cov(p[mask].T))[1][:,0]
        if normal[2]<0:
            normal *= -1
        mask = np.abs((p-c)@normal)<radius
    height = -c@normal
    if normal[2]<np.cos(np.deg2rad(10.)) or not .15<height<.8:
        return None
    return dict(up=normal,height=height,support=mask.mean())


def summarize(frames):
    """One anchor exposure per physical track: the closest contributing view."""
    objects = clusters(frames)
    anchors = {}
    for obj in objects:
        i = min(obj['ids'],key=lambda x:np.linalg.norm(
                frames[x]['T_local_camera'][:2,3]-obj['xy']))
        obj['anchor'] = int(i)
        if str(i) not in anchors:
            frame = frames[i]
            anchors[str(i)] = dict(id=frame['id'],T=frame['T_local_camera'],plane=sidewalk(frame))
    return dict(objects=objects,anchors=anchors)


def packet(summary):
    def plain(v):
        return v.tolist()
    return zlib.compress(json.dumps(summary,default=plain,allow_nan=False,
                                    separators=(',',':'),sort_keys=True).encode(),1)


def decode(payload):
    summary = json.loads(zlib.decompress(payload))
    for obj in summary['objects']:
        obj['xy'] = np.asarray(obj['xy'])
    for anchor in summary['anchors'].values():
        anchor['T'] = np.asarray(anchor['T'])
    return summary


def choose(first,second):
    """Competing assignments sharing >50% support are the same mode."""
    options = hypotheses(first,second)
    if not options:
        return None,None
    best = options[0]
    rival = next((row for row in options[1:] if
                  2*len(set(best['pairs'])&set(row['pairs']))<=len(best['pairs'])),None)
    return best,rival


def proposal(first,second):
    top,rival = choose(first,second)
    summary = dict(accepted=False,tracks=[len(first),len(second)])
    if top is None:
        return summary
    coords = [np.stack([group[j[k]]['xy'] for j in top['pairs']])
              for k,group in enumerate([first,second])]
    # Avoid a rotationally ambiguous string of equally spaced identical trees.
    width = min(float(np.linalg.svd(c-c.mean(0),compute_uv=False)[1]/np.sqrt(len(c)))
                for c in coords)
    rmse = float(np.sqrt(np.mean(top['residual']**2)))
    score = 0. if rival is None else float(rival['score'])
    ok = len(top['pairs'])>=5 and width>=.4 and rmse<=.18 and top['score']>=1.2*score
    return dict(summary,accepted=bool(ok),best=top,rival=rival,rmse=rmse,width=width)


def leveled(anchor):
    T = anchor['T'].copy()
    plane = anchor['plane']
    if plane is None:
        return None
    up = np.array(plane['up'])
    axis = np.cross(up,[0.,0.,1.])
    length = np.linalg.norm(axis)
    if length>1e-8:
        R = Rotation.from_rotvec(axis*np.arcsin(length)/length).as_matrix()
        T[:3,:3] = R@T[:3,:3]
    T[2,3] = plane['height']
    return T


def estimates(best,first,second):
    """No label-selected camera pairs. Report every track, including aliases."""
    xy = [np.stack([group['objects'][j[k]]['xy'] for j in best['pairs']])
          for k,group in enumerate([first,second])]
    R,t = best['R'],best['t']
    out = []
    for n,pair in enumerate(best['pairs']):
        a,b = [group['anchors'][str(group['objects'][idx]['anchor'])]
               for group,idx in zip((first,second),pair)]
        ta,tb = a['T'],b['T']
        G = np.eye(4)
        G[:2,:2],G[:2,3] = R,t
        G[2,3] = tb[2,3]-ta[2,3]
        item = dict(ids=[a['id'],b['id']],coarse=np.linalg.inv(tb)@G@ta,
                    map_coarse=G.copy())
        ta,tb = leveled(a),leveled(b)
        if ta is not None and tb is not None:
            # Local refit at each object with at least four nearby matches.
            distance = np.linalg.norm(xy[0]-xy[0][n],axis=1)
            use = distance<=max(12.,np.sort(distance)[3])
            Rl,tl = fit(xy[0][use],xy[1][use])
            G[2,3] = 0.
            item['plane'] = np.linalg.inv(tb)@G@ta
            G[:2,:2],G[:2,3] = Rl,tl
            # Keep the map transform in the original (not plane-leveled) frame.
            local = np.linalg.inv(tb)@G@ta
            item.update(local=local,neighbors=np.where(use)[0],
                        map_local=b['T']@local@np.linalg.inv(a['T']))
        out.append(item)
    return out


def evaluate(packets,cap):
    size = sum(map(len,packets))
    if size>cap:
        return dict(skipped='budget',bytes_required=size)
    sides = [decode(p) for p in packets]
    objects = [s['objects'] for s in sides]
    primary = proposal(*objects)
    tall = proposal(*[[o for o in rows if o['height']>=1.2] for rows in objects])
    # Isolate stability of a track's position, not whether we can *find*
    # tracks at all with single views. Keep the tracks and the anchors fixed.
    first_xy = proposal(*[[dict(o,xy=np.asarray(o['cloud'][0])) for o in rows]
                           for rows in objects])
    output = dict(primary=primary,tall_only=tall,first_xy=first_xy,
                  packet_bytes=list(map(len,packets)),bytes=size,
                  observations=[sum(len(x['ids']) for x in group) for group in objects])
    if primary['accepted']:
        output['estimates'] = estimates(primary['best'],*sides)
    return output

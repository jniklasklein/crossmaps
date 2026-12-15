"""Short local object submaps for E13. No reference poses or cross-agent IDs."""
from dataclasses import dataclass
import io
import json
import struct
import zlib

import cv2
import numpy as np
from scipy.spatial import cKDTree

from s3e_replay import ev

# Distinct measured exposures on each robot, at least twice the E8 baseline.
BASELINE = .24


@dataclass
class Patch:
    descriptor: np.ndarray
    points: np.ndarray
    counts: int = 1


@dataclass
class Submap:
    frames: tuple
    # T_anchor_earlier; second (latest) camera is the canonical local origin.
    step: np.ndarray
    tracks: list


def unit(x):
    return x/max(1e-8,np.linalg.norm(x))


def patches(frame,T):
    for surface in frame['surfaces']:
        d = surface.get('capture_dino')
        if d is None:
            d = surface.get('dino')
        xyz = surface.get('points_camera')
        if d is None or xyz is None or surface.get('recognition_only'):
            continue
        p = np.asarray(xyz).reshape(-1,3)
        p = p[np.isfinite(p).all(axis=1)&(p[:,2]>.2)&(p[:,2]<=8.)]
        if len(p)<8 or not np.isfinite(d).all() or np.linalg.norm(d)<1e-6:
            continue
        yield Patch(unit(np.asarray(d)),ev.geometry.transform(p,T))


def overlap(x,y):
    # Partially visible objects do not need identical masks. Symmetric
    # evidence prevents a tiny patch from explaining an entire wall.
    ab = cKDTree(x).query(y,distance_upper_bound=.12)[0]
    ba = cKDTree(y).query(x,distance_upper_bound=.12)[0]
    return np.sqrt(np.isfinite(ab).mean()*np.isfinite(ba).mean())


def match(left,right,T):
    candidates = []
    for i,a in enumerate(left):
        p = ev.geometry.transform(a.points,T)
        for j,b in enumerate(right):
            sim = float(a.descriptor @ b.descriptor)
            if sim<.8:
                continue
            coverage = overlap(p,b.points)
            if coverage>=.25:
                candidates.append((sim*coverage,i,j))
    used_a,used_b = set(),set()
    for quality,i,j in sorted(candidates,reverse=True):
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
            yield quality,i,j


def build(early,late,step):
    if early['source_id']!=late['source_id'] or early['robot_id']!=late['robot_id']:
        raise ValueError('Different local tracks')
    first = list(patches(early,step))
    second = list(patches(late,np.eye(4)))
    tracks = []
    seen_a,seen_b = set(),set()
    for _,i,j in match(first,second,np.eye(4)):
        seen_a.add(i)
        seen_b.add(j)
        a,b = first[i],second[j]
        points = ev.geometry.voxel_sample(np.vstack((a.points,b.points)),size=.04,limit=128)[0]
        tracks.append(Patch(unit(a.descriptor+b.descriptor),points,2))
    for parts,seen in ((first,seen_a),(second,seen_b)):
        for i,item in enumerate(parts):
            if i not in seen:
                xyz = ev.geometry.voxel_sample(item.points,size=.04,limit=64)[0]
                tracks.append(Patch(item.descriptor,xyz))
    return Submap((early,late),step,tracks)


def encode(sub):
    """Count every transferred field, including supporting image packets."""
    stream = io.BytesIO()
    def field(raw):
        stream.write(struct.pack('<I',len(raw)))
        stream.write(raw)

    field(np.asarray(sub.step,dtype='<f8').tobytes())
    for f in sub.frames:
        meta = {k:f[k] for k in ('id','robot_id','source_id','stamp_ns')}
        field(json.dumps(dict(meta,K=f['K'].tolist()),separators=(',',':')).encode())
        z = np.where((f['depth']>0)&(f['depth']<=8.),f['depth'],0.)
        for ext,mat,options in (('.jpg',f['rgb'],[cv2.IMWRITE_JPEG_QUALITY,96]),
                                ('.png',np.rint(1000*z).astype(np.uint16),[])):
            ok,buf = cv2.imencode(ext,mat,options)
            if not ok:
                raise ValueError('Codec failed')
            field(buf.tobytes())
    for track in sub.tracks:
        stream.write(bytes([track.counts]))
        field(np.asarray(track.descriptor,dtype='<f2').tobytes())
        field(np.asarray(track.points,dtype='<f4').tobytes())
    return zlib.compress(stream.getvalue(),1)


def decode(payload):
    raw = zlib.decompress(payload)
    stream = io.BytesIO(raw)
    def field():
        n, = struct.unpack('<I',stream.read(4))
        data = stream.read(n)
        if len(data)!=n:
            raise ValueError('Truncated submap')
        return data
    step = ev.rigid(np.frombuffer(field(),'<f8').reshape(4,4))
    frames = []
    for _ in range(2):
        f = json.loads(field())
        f['K'] = np.array(f['K'])
        f['rgb'] = cv2.imdecode(np.frombuffer(field(),np.uint8),cv2.IMREAD_COLOR)
        f['depth'] = cv2.imdecode(np.frombuffer(field(),np.uint8),cv2.IMREAD_UNCHANGED).astype(np.float32)/1000.
        frames.append(f)
    tracks = []
    while stream.tell()<len(raw):
        counts = stream.read(1)[0]
        d = np.frombuffer(field(),'<f2').astype(np.float32)
        points = np.frombuffer(field(),'<f4').reshape(-1,3)
        tracks.append(Patch(unit(d),points,counts))
    return Submap(tuple(frames),step,tracks)


def windows(frames, limit=4, stops=False):
    """Distinct exposures in chronological order. Rank local windows only."""
    unique = []
    counts = []
    known = set()
    for f in sorted(frames,key=lambda x:x['stamp_ns']):
        k = f['source_id'],f['stamp_ns']
        if k in known:
            raise ValueError('Duplicate exposure')
        known.add(k)
        if unique:
            g = unique[-1]
            m,r = ev.geometry.pose_delta(f['T_local_camera'],g['T_local_camera'])
            if m<.09 and r<.1:
                unique[-1] = f
                counts[-1] += 1
                continue
        unique.append(f)
        counts.append(1)
    if stops:
        # A long traversal need not evict an older settled view. Never use
        # route annotations or the other camera's time to detect a stop.
        unique = [f for f,n in zip(unique,counts) if n>=2]
    for i,b in enumerate(unique):
        for a in reversed(unique[max(0,i-limit):i]):
            if a['source_id']!=b['source_id']:
                continue
            step = np.linalg.inv(b['T_local_camera']) @ a['T_local_camera']
            if .09 <= np.linalg.norm(step[:3,3]) <= 2.:
                yield a,b,step


def refit(a,b):
    fit = ev.geometry.verify_rgbd(a,b,**ev.VERIFY)
    return ev.rigid(fit['T_target_source']) if fit['ok'] else None

"""Receipt-ordered terminal replay. No site or world reference before judging."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np

from annex_score import opaque, rigid, sha, surfaces

FLEET = ('rover_a','rover_b','rover_c','rover_d')
INDICES = [i for i in range(128) if i<112 or i%4<2]


def jobs(directory):
    queue = []
    for path in directory.glob('*.npz'):
        with np.load(path,allow_pickle=False) as data:
            index,robot,block = (data[key].item() for key in ('index','robot','block'))
            if type(index)!=int or robot!=FLEET[index%4] or block!=0:
                raise ValueError(f'Bad terminal frame {path.name}')
        queue.append((index,robot,block,path))
    queue.sort()
    if [v[0] for v in queue]!=INDICES:
        raise ValueError('Terminal survey incomplete or duplicate index')
    return queue


def rgbd(folder):
    frames = []
    for idx,robot,_,path in jobs(folder/'captures'):
        with np.load(path,allow_pickle=False) as data:
            image,depth,K = data['rgb'],data['depth'],data['K']
            if (image.dtype!=np.uint8 or image.shape!=(*depth.shape,3)
                    or depth.ndim!=2 or depth.dtype!=np.float32
                    or K.shape!=(3,3) or not np.isfinite(K).all() or min(K[0,0],K[1,1])<=0):
                raise ValueError('Invalid RGB-D frame')
            frames.append(dict(id=path.stem,robot_id=robot,index=idx,arrival_s=idx*.5,
                               source_id=robot+':terminal',session_id='terminal-'+robot,
                               stamp_ns=(idx+1)*500_000_000,calibration_id=opaque(K.tolist()),
                               rgb=cv2.cvtColor(image,cv2.COLOR_RGB2BGR),depth=depth,K=K,
                               T_local_camera=rigid(data['T_local_camera'])))
    return frames


def load(folder):
    frames = rgbd(folder)
    for f in frames:
        name = f['id']+'.npz'
        with np.load(folder/'features'/name,allow_pickle=False) as packet:
            meta = json.loads(packet['metadata'].item())
            desc = packet['global_descriptor']
            if (meta['id']!=f['id'] or meta['robot_id']!=f['robot_id']
                    or meta['input_sha256']!=sha(folder/'captures'/name)
                    or desc.shape!=(384,) or not np.isfinite(desc).all() or not np.linalg.norm(desc)):
                raise ValueError('Frame and feature provenance mismatch')
            f.update(global_descriptor=desc,feature_space_id=meta['feature_space_id'],
                     surfaces=surfaces(meta,packet,f['robot_id'],0))
    if len({f['feature_space_id'] for f in frames})!=1:
        raise ValueError('Mixed feature spaces')
    return frames


def truth(folder,frames):
    labels = json.loads((folder/'truth.json').read_bytes())
    if set(labels)!={f['id'] for f in frames}:
        raise ValueError('Different camera inventory')
    for f in frames:
        row = labels[f['id']]
        pixels = cv2.cvtColor(f['rgb'],cv2.COLOR_BGR2RGB).tobytes()+f['depth'].tobytes()
        if hashlib.sha256(pixels).hexdigest()!=row['pixels']:
            raise ValueError('Wrong camera telemetry')
        row['T_world_camera'] = rigid(row['T_world_camera'])
    return labels


def extract(folder):
    import annex_features
    import collab_config
    load_profile = collab_config.load_config

    def profile(path):
        cfg = load_profile(path)
        a,b = cfg['robots']
        # Only the local semantic nodes are created. No ROS bridges or
        # physical rover sessions. Each node has independent map state.
        cfg['robots'] = [dict((a,b)[j%2],id=name,domain_id=80+j)
                         for j,name in enumerate(FLEET)]
        return cfg

    with patch.object(annex_features,'jobs',jobs), patch.object(collab_config,'load_config',profile):
        annex_features.run(folder/'captures',folder/'features')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    extract(parser.parse_args().folder)

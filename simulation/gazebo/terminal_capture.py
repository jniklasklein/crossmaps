"""Four independent Gazebo RGB-D rigs at reproducible terminal survey stops.

This is a calibrated stop survey, not driving or a localization benchmark.
The local transform uses the commanded motion relative to each rig's own
first stop. Telemetry and island IDs stay in the offline judge.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import secrets
import subprocess
import sys
import threading
import time
from unittest.mock import patch
import xml.etree.ElementTree as ET

import cv2
import numpy as np

import annex_capture as rig
import annex_world
import terminal_world

SEED = 416291
# Four views per island. Each of the six pairs shares exactly one island
# visited at different times. Block coordinates are NEVER reset at a stop.
ROUTES = {
    'rover_a': (1, 2, 0, 9, 4, 10, 8, 11),
    'rover_b': (5, 0, 6, 12, 17, 16, 18, 19),
    'rover_c': (13, 4, 14, 20, 15, 12, 3),
    'rover_d': (21, 8, 22, 16, 23, 20, 7),
}


def batches(sites):
    catalog = {s['id']:s for s in sites}
    rng = np.random.default_rng(SEED)
    for step in range(32):
        batch = {}
        for j, (name, visits) in enumerate(ROUTES.items()):
            if step >= 4 * len(visits):
                continue
            site = catalog[visits[step//4]]
            turn = step%4
            xyz = site['poses'][3-turn if j%2 else turn]
            target = rig.transform(*(xyz + rng.uniform(-.10,.10,3)))
            batch[name] = (site, target, 4*step+j)
        yield batch


def build(folder):
    # Reuse the two calibrated CAD assemblies exactly. Clone their sensors
    # onto separate Gazebo topics, without introducing more physical profiles.
    with patch.object(annex_world, 'populate', terminal_world.populate):
        path, sites, mounts = rig.build(folder)
    tree = ET.parse(path)
    world = tree.find('world')
    for base, copy in [('rover_a','rover_c'), ('rover_b','rover_d')]:
        model = deepcopy(world.find(f"model[@name='{base}']"))
        model.set('name',copy)
        for tag in model.iter():
            if tag.text:
                tag.text = tag.text.replace(base,copy)
        mounts[copy] = mounts[base].copy()
        world.append(model)
    for j,key in enumerate(ROUTES):
        model = world.find(f"model[@name='{key}']")
        model.find('pose').text = f'{j} -55 .002 0 0 0'
    tree.write(folder/'terminal.sdf', encoding='utf-8', xml_declaration=True)
    return folder/'terminal.sdf', sites, mounts


def record(raw, env, sites, mounts, streams, gui):
    origins, labels = {}, {}
    digests = set()
    with ThreadPoolExecutor(max_workers=4) as pool:
        for step, batch in enumerate(batches(sites)):
            if gui.poll() is not None:
                raise RuntimeError('Viewer closed before survey completed')
            commands = [pool.submit(rig.place,env,k,target) for k,(_,target,_) in batch.items()]
            for command in commands:
                command.result()
            for k,(site,target,index) in batch.items():
                stamp,pair,K,actual = streams.capture(k,target,30.)
                rgb = cv2.cvtColor(rig.decode_rgb(rig.encode_rgb(pair[0])[1]),cv2.COLOR_BGR2RGB)
                depth = rig.decode_depth(rig.encode_depth(pair[1])[1])
                digest = hashlib.sha256(rgb.tobytes()+depth.tobytes()).hexdigest()
                if digest in digests or np.count_nonzero(depth>0)<depth.size//5:
                    raise RuntimeError(f'Repeated or empty frame at {index}')
                digests.add(digest)
                origin = origins.setdefault(k,np.linalg.inv(target))
                key = hashlib.sha256(f'terminal-{SEED}-{index}'.encode()).hexdigest()[:20]
                np.savez_compressed(raw/(key+'.npz'),rgb=rgb,depth=depth,K=K,index=index,
                                    robot=k,block=0,T_local_camera=origin@target@mounts[k])
                labels[key] = dict(room=site['id'],kind=site['kind'],stamp_ns=stamp,
                                   T_world_camera=(actual@mounts[k]).tolist(),pixels=digest)
            print(f'Batch {step+1}/32: {len(labels)} captures',flush=True)
    (raw.parent/'truth.json').write_text(json.dumps(labels,indent=2))

def run(folder, helper):
    folder.mkdir()
    raw = folder/'captures'
    raw.mkdir()
    world,sites,mounts = build(folder)
    env,_ = rig.environments(sys.executable,folder)
    env['GZ_PARTITION'] += '_terminal_'+secrets.token_hex(8)
    streams = rig.Streams()
    children = []
    with (folder/'gazebo.log').open('xb') as log, patch.object(rig,'ROBOTS',tuple(ROUTES)):
        def launch(key,cmd,reader=False):
            proc = subprocess.Popen(cmd,env=env,stdout=subprocess.PIPE if reader else log,
                                    stdin=subprocess.PIPE,stderr=log,start_new_session=True)
            children.append((key,proc))
            if reader:
                threading.Thread(target=streams.read,args=(key,proc.stdout),daemon=True).start()
            return proc
        try:
            gz = ['gz','sim','--force-version','8']
            sim = launch('server',gz+['-s','-r','-v','3','--seed',str(SEED),str(world)])
            for key in (*ROUTES,'terminal_evaluation'):
                launch(key,[str(helper),key],True)
            gui = launch('viewer',gz+['-g','-v','2'])
            start = time.monotonic()
            while not all(k in streams.latest for k in ROUTES):
                if streams.error:
                    raise streams.error
                if sim.poll() is not None or gui.poll() is not None or time.monotonic()-start>110:
                    raise RuntimeError(f'Gazebo startup failed; inspect {log.name}')
                time.sleep(.15)
            record(raw,env,sites,mounts,streams,gui)
            # Keep the world interactive, not four unneeded RGB-D streams.
            readers = [child for child in children if child[0] in (*ROUTES,'terminal_evaluation')]
            rig.stop_owned(readers,grace=4.)
            children[:] = [child for child in children if child not in readers]
            print('Terminal survey complete. Close this Gazebo viewer to stop.',flush=True)
            while gui.poll() is None and sim.poll() is None:
                time.sleep(.5)
        finally:
            rig.stop_owned(children,grace=4.)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder',type=Path)
    parser.add_argument('--helper',type=Path,default=rig.HERE/'.build/gz_capture')
    args = parser.parse_args()
    try:
        run(args.folder.resolve(),args.helper.resolve())
    except KeyboardInterrupt:
        pass

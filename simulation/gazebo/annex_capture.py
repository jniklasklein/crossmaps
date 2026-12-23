"""Controlled Gazebo camera-stop survey. No ROS, live map or external endpoints.

Run in a new directory with the simulation Python after building gz_capture.
For retrieval, each survey block has its OWN origin. No world poses are passed
to the network, the ranker or the independent pair verifier.
"""
import argparse
import hashlib
import json
import math
from pathlib import Path
import secrets
import signal
import subprocess
import sys
import threading
import time
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from bridge_codec import LatestRgbdPair, camera_calibration, encode_depth, encode_rgb, stamp_ns
from generate_world import CALIBRATION_PATH, node, plugin, pose, rover, validate_calibration
from ground_truth import matrix, timestamp
from run import HERE, environments, stop_owned
from collab_transport import decode_depth, decode_rgb

ROBOTS = ('rover_a','rover_b')
SEED = 2601215


def transform(x,y,yaw):
    c,s = math.cos(yaw),math.sin(yaw)
    return np.array([[c,-s,0.,x],[s,c,0.,y],[0.,0.,1.,.002],[0.,0.,0.,1.]])


def survey(rooms):
    """Fixed paired cameras, distinct paths. Repeat no frames at any scale."""
    rng = np.random.default_rng(SEED)
    for room in rooms:
        stops = np.asarray(room['poses'],float)
        for robot in reversed(ROBOTS):
            if robot=='rover_a' and room['kind']!='reference':
                continue
            n = (12 if robot=='rover_a' else 8) if room['kind']=='reference' else len(stops)
            path = np.linspace(0,len(stops)-1,n)
            if robot=='rover_a':
                path = path[::-1]
            for i,t in enumerate(path):
                x,y,yaw = [np.interp(t,np.arange(len(stops)),v) for v in stops.T]
                if robot=='rover_a':
                    x += rng.uniform(-.12,.12)
                    y -= rng.uniform(.10,.24)
                    yaw += rng.uniform(-.13,.13)
                yield robot, room, i, transform(x,y,yaw)


def build(folder):
    from annex_world import populate
    calib = json.loads(CALIBRATION_PATH.read_text())
    validate_calibration(calib)
    sdf = ET.Element('sdf', version='1.9')
    world = node(sdf,'world',name='crossmaps_annex')
    physics = node(world,'physics',name='default',type='ignored')
    node(physics,'max_step_size',.005)
    node(physics,'real_time_factor',1.)
    for name, cls in [('physics','Physics'),('user-commands','UserCommands'),
                      ('scene-broadcaster','SceneBroadcaster')]:
        plugin(world,name,cls)
    node(plugin(world,'sensors','Sensors'),'render_engine','ogre2')
    scene = node(world,'scene')
    node(scene,'ambient','.77 .77 .77 1')
    node(scene,'background','.6 .64 .68 1')
    node(scene,'shadows','false')
    light = node(world,'light',name='sun',type='directional')
    node(light,'cast_shadows','false')
    node(light,'diffuse','.50 .49 .47 1')
    node(light,'specular','.08 .08 .08 1')
    node(light,'direction','.25 .7 -.85')
    assets = folder/'assets'
    assets.mkdir()
    rooms = populate(world,assets)
    mounts = {}
    for robot in ROBOTS:
        # Rigid camera survey: keep calibrated sensor, CAD and pose telemetry.
        entry = calib['robots'][robot]
        rover(world,robot,(0. if robot=='rover_a' else 2.,-1.,.002),6.,entry,960,540)
        model = world.find(f"model[@name='{robot}']")
        model.remove(model.find("plugin[@filename='gz-sim-diff-drive-system']"))
        for link in model.findall('link'):
            node(link,'gravity','false')
            for item in link.findall('collision') + link.findall("sensor[@type='gpu_lidar']"):
                link.remove(item)
        for joint in model.findall('joint'):
            joint.set('type','fixed')
            if joint.find('axis') is not None:
                joint.remove(joint.find('axis'))
        mount = entry['camera_optical']
        mounts[robot] = np.asarray(matrix(dict(position=dict(zip('xyz',mount['translation'])),
                                     orientation=dict(zip('xyzw',mount['quaternion_xyzw'])))))
    path = folder/'annex.sdf'
    ET.indent(sdf)
    ET.ElementTree(sdf).write(path,encoding='utf-8',xml_declaration=True)
    return path, rooms, mounts

class Streams:
    def __init__(self):
        self.cond = threading.Condition()
        self.latest = {}
        self.log = {}
        self.error = None
        self.calibration = {}

    def read(self, robot, pipe):
        join = LatestRgbdPair()
        try:
            for line in pipe:
                row = json.loads(line)
                kind, msg = row['kind'], row['message']
                with self.cond:
                    if kind=='info':
                        self.calibration[robot] = np.asarray(camera_calibration(msg)['k']).reshape(3,3)
                    elif kind in ('rgb','depth'):
                        join.add(kind,msg)
                        pair = join.take_latest()
                        if pair:
                            self.latest[robot] = (stamp_ns(pair[0]),pair)
                    elif kind in ROBOTS:
                        p, = [v for v in msg['pose'] if v.get('name')==kind]
                        ts = timestamp(p.get('header',{}).get('stamp') or msg['header']['stamp'])
                        self.log[kind] = (self.log.get(kind,[])+[(ts,np.asarray(matrix(p)))])[-24:]
                    self.cond.notify_all()
            raise IOError('Capture process exited')
        except Exception as exc:
            with self.cond:
                self.error = exc
                self.cond.notify_all()

    def capture(self,robot,target,timeout):
        deadline = time.monotonic()+timeout
        with self.cond:
            while time.monotonic()<deadline:
                if self.error:
                    raise self.error
                ts,pair = self.latest.get(robot,(-1,None))
                poses = self.log.get(robot,[])
                # Wait for the rig to settle and bracket the exact-stamp
                # pair with measured world poses. Never use requested truth.
                window = [(stamp,M) for stamp,M in poses if ts-650_000_000 <= stamp <= ts+200_000_000]
                if (pair and robot in self.calibration and window and window[0][0] <= ts-400_000_000
                        and window[-1][0]>=ts and all(np.abs(M-target).max()<1e-5 for _,M in window)):
                    return ts,pair,self.calibration[robot],window[-1][1]
                self.cond.wait(.1)
            raise TimeoutError(f'{robot} missing stable capture: camera={ts}, poses={poses[-1:]}, target={target}')


def place(env,robot,M):
    yaw = math.atan2(M[1,0],M[0,0])
    request = (f'name: "{robot}" position: {{ x: {M[0,3]} y: {M[1,3]} z: {M[2,3]} }} '
               f'orientation: {{ z: {math.sin(yaw/2)} w: {math.cos(yaw/2)} }}')
    response = subprocess.run(['gz','service','-s','/world/crossmaps_annex/set_pose',
        '--reqtype','gz.msgs.Pose','--reptype','gz.msgs.Boolean','--timeout','5000','--req',request],
        env=env,capture_output=True,text=True,timeout=10,check=True)
    if 'data: true' not in response.stdout:
        raise RuntimeError(f'Could not place camera: {response.stdout} {response.stderr}')


def run(folder,limit):
    folder.mkdir()
    raw = folder/'captures'
    raw.mkdir()
    world,rooms,mounts = build(folder)
    env,_ = environments(sys.executable,folder)
    env['GZ_PARTITION'] += '_annex_'+secrets.token_hex(8)
    children = []
    streams = Streams()
    origins,truth = {},{}
    pixels = set()
    with (folder/'gazebo.log').open('xb') as log:
        try:
            sim = subprocess.Popen(['gz','sim','--force-version','8','-s','-r','-v','3',
                                    '--seed',str(SEED),str(world)], env=env,stdout=log,stderr=log,
                                   start_new_session=True)
            children.append(('server',sim))
            for robot in (*ROBOTS,'evaluation'):
                proc = subprocess.Popen([str(HERE/'.build/gz_capture'),robot],env=env,stdout=subprocess.PIPE,
                                        stdin=subprocess.PIPE,stderr=log,start_new_session=True)
                children.append((robot,proc))
                threading.Thread(target=streams.read,args=(robot,proc.stdout),daemon=True).start()
            start = time.monotonic()
            while not all(k in streams.latest for k in ROBOTS):
                if streams.error:
                    raise streams.error
                if sim.poll() is not None or time.monotonic()-start>85:
                    raise RuntimeError(f'Gazebo startup failed; inspect {log.name}')
                time.sleep(.15)
            gui = subprocess.Popen(['gz','sim','--force-version','8','-g','-v','2'],
                                  env=env,stdout=log,stderr=log,start_new_session=True)
            children.append(('viewer',gui))
            prev = None
            for index,(robot,room,i,target) in enumerate(survey(rooms)):
                if limit and index>=limit:
                    break
                if prev and prev!=robot:
                    place(env,prev,transform(0.,-1.,0.))
                prev = robot
                place(env,robot,target)
                stamp,pair,K,actual = streams.capture(robot,target,12.)
                rgb = cv2.cvtColor(decode_rgb(encode_rgb(pair[0])[1]),cv2.COLOR_BGR2RGB)
                depth = decode_depth(encode_depth(pair[1])[1])
                digest = hashlib.sha256(rgb.tobytes()+depth.tobytes()).hexdigest()
                if digest in pixels or np.count_nonzero(depth>0)<depth.size//5:
                    raise RuntimeError(f'Repeated or empty frame at {index}')
                pixels.add(digest)
                # Independent local gauge, ideal commanded within-room motion.
                # DO NOT expose the world offsets, poses or room names.
                block = room['id']
                origin = origins.setdefault((robot,block),np.linalg.inv(target))
                local = origin @ target @ mounts[robot]
                key = hashlib.sha256(f'annex-{SEED}-{index}'.encode()).hexdigest()[:20]
                np.savez_compressed(raw/(key+'.npz'),rgb=rgb,depth=depth,K=K,index=index,
                                    robot=robot,block=block,T_local_camera=local)
                truth[key] = dict(room=block,kind=room['kind'],stamp_ns=stamp,
                                  T_world_camera=(actual @ mounts[robot]).tolist(),pixels=digest)
                print(index+1,robot,block,i,stamp,flush=True)
            (folder/'truth.json').write_text(json.dumps(truth,indent=2))
            print('Survey complete; close the Gazebo viewer or press Ctrl-C to stop.',flush=True)
            while gui.poll() is None and sim.poll() is None:
                time.sleep(.5)
        finally:
            stop_owned(children,grace=4.)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('--limit',type=int,default=0,help='smoke: stop collecting after N poses')
    args = parser.parse_args()
    try:
        run(args.out.resolve(),args.limit)
    except KeyboardInterrupt:
        pass

"""Capture isolated, paired Gazebo RGB-D on a micro-route or full benchmark (no ROS/coordinator).

Use the perception Python and a recorded/rebuilt rendezvous maze:
    python simulation/gazebo/probes/record_warp_clip.py --world /path/to/world/crossmaps_lab.sdf --out /tmp/NEW_clip
To regenerate the reference fixture if no recording exists (from repo root):
    python simulation/gazebo/generate_world.py --scenario maze --maze-furnishings detailed --maze-route atrium-revisit --camera-hz 3 --camera-width 960 --output /tmp/NEW_world
For the distinct furnished-office transfer, use --scenario lab instead, and
record with --profile office-revisit --frames 36. This uses the office's own
ground-truth instance definitions; it does not reuse maze labels or recordings.

Source inputs: BGR, axial metre depth, K and wheel-odometry optical pose.
Evaluation only: capture-time Gazebo model pose and depth-checked SDF instance IDs.
Existing output paths are never reused. Static geometry and camera calibration stay
unchanged. Micro-routes start inside one room. --profile whole-maze instead
starts in the original bays and follows the world's entire declared itinerary.
"""
import argparse
from collections import deque
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urlparse

import cv2
import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM.parents[1] / 'crossmaps_dino_experimental'))
from bridge_codec import camera_calibration, encode_depth, encode_rgb, stamp_ns
from benchmark_route import Route, poses_now
from collab_evaluation import associate, mount
from ground_truth import ROBOTS, TruthBuffer, matrix, timestamp
from object_truth import ObjectTruth
from run import environments, stop_owned

STARTS = {'rover_a': (-.40, 4.93, 1.52), 'rover_b': (.40, 4.93, 1.62)}
ROUTE_STARTS = {
    'reference': STARTS,
    # Separate furnished office, separate physical-instance ontology. Open aisle
    # facing chair, shelves and desk; independent of any estimator predictions.
    'office-revisit': {'rover_a': (.16,-.77,.12), 'rover_b': (-.22,.42,-.07)},
    # Same static maze, independently generated runs: both see the atrium from
    # different distances/bearings. Never select poses or frames by label score.
    'redesign-approach': {'rover_a': (-.54, 4.88, 1.48), 'rover_b': (.55, 4.84, 1.68)},
    'redesign-oblique': {'rover_a': (-.86, 5.12, 1.21), 'rover_b': (.77, 4.73, 1.89)},
    'redesign-pump': {'rover_a': (-.52, .60, 1.37), 'rover_b': (.52, .66, 1.77)},
}
STRIDE = 4
MAX_DISK = 192 * 1024**2


def command(robot, seconds, profile='reference'):
    """Bounded commands, in sim time; never sent to ROS or the shared partition."""
    if robot not in STARTS: raise ValueError('Unknown simulated rover')
    sign = 1 if robot == 'rover_a' else -1
    if profile=='office-revisit':
        if .6<=seconds<3.6:return .17,0.
        if 3.6<=seconds<6.:return .04,sign*.27
        if 7.4<=seconds<10.:return .06,-sign*.29
        return 0.,0.
    if profile == 'redesign-approach':
        if .6 <= seconds < 3.: return .14, sign*.08
        if 3. <= seconds < 4.6: return 0., -sign*.30
        if 4.6 <= seconds < 6.8: return .06, sign*.18
        return 0., 0.
    if profile == 'redesign-oblique':
        if .5 <= seconds < 2.4: return .16, -sign*.09
        if 2.4 <= seconds < 4.2: return 0., sign*.38
        if 4.2 <= seconds < 7.: return .08, -sign*.23
        return 0., 0.
    if profile == 'redesign-pump':
        if .3 <= seconds < 2.3: return .16, 0.
        if 2.3 <= seconds < 3.6: return 0., sign*.32
        if 3.6 <= seconds < 5.: return .05, -sign*.26
        return 0., 0.
    if profile != 'reference': raise ValueError('Unknown camera route')
    if 1 <= seconds < 4: return .16, 0.
    if 4 <= seconds < 6.4: return 0., sign * .22
    if 6.4 <= seconds < 8.8: return 0., -sign * .22
    return 0., 0.


def prepare(world, out, starts=None, *, layout='maze'):
    root = ET.parse(world)
    marker={'maze':'maze_architecture','office':'room_architecture'}.get(layout)
    if not marker or root.find(f'./world/model[@name="{marker}"]') is None:
        raise ValueError(f'Expected the generated {layout} layout; refusing to run another world.')
    for r, (x, y, yaw) in (STARTS if starts is None else starts).items():
        pose = root.find('./world/model[@name="%s"]/pose' % r)
        if pose is None: raise ValueError('Missing rover: ' + r)
        pose.text = f'{x} {y} .002 0 0 {yaw}'
    # Keep relative visual resource paths meaningful when copying the SDF.
    for uri in root.iter('uri'):
        s = uri.text or ''
        # Generated DAE geometry travels with the world (including archives).
        local_mesh = world.parent/'assets'/Path(unquote(urlparse(s).path)).name
        if local_mesh.suffix == '.dae' and local_mesh.is_file():
            uri.text = local_mesh.resolve().as_uri()
        elif '://' not in s and not Path(s).is_absolute():
            uri.text = (world.parent / s).resolve().as_uri()
    root.write(out, encoding='utf-8', xml_declaration=True)


def record(world, out, frames, profile='reference'):
    whole = profile == 'whole-maze'
    if not whole and not 12 <= frames <= 60: raise ValueError('Expected 12..60 frames per rover')
    if not whole and profile not in ROUTE_STARTS: raise ValueError('Unknown camera route')
    source = world.resolve(strict=True)
    scene = json.loads((source.parent / 'scene.json').read_text())
    starts = scene['benchmark']['spawns'] if whole else ROUTE_STARTS[profile]
    route = Route(scene['benchmark'], out.name) if whole else None
    base_camera = {r: mount(scene['robots'][r]['camera_optical']) for r in ROBOTS}
    out.mkdir(parents=False, exist_ok=False)
    (out / 'evaluation').mkdir()
    for r in ROBOTS:
        (out/r).mkdir()
        (out/'evaluation'/r).mkdir()
    generated = out / 'capture_world.sdf'
    layout='office' if profile=='office-revisit' else 'maze'
    prepare(source, generated, starts,layout=layout)
    if profile == 'redesign-pump' and ET.parse(source).find('./world/model[@name="pump_gallery"]') is None:
        raise ValueError('This route requires the pump gallery in the unchanged rendezvous maze.')
    native, _ = environments(sys.executable, out)
    # Never use the main installation's default partition, bridge, lock or GUI.
    native['GZ_PARTITION'] = 'crossmaps_sim_clip_' + uuid.uuid4().hex
    native['GZ_IP'] = '127.0.0.1'
    gz = shutil.which('gz', path=native['PATH'])
    helper = SIM / '.build/gz_capture'
    if not gz or not helper.is_file(): raise RuntimeError('Gazebo and the prebuilt gz_capture helper are required')
    q = queue.Queue(maxsize=24)
    closing = threading.Event()
    def reader(name, pipe):
        for line in pipe:
            while not closing.is_set():
                try:
                    q.put((name,line), timeout=.2)
                    break
                except queue.Full:
                    continue
            if closing.is_set(): return
    children = []
    procs = {}
    rows = {r: [] for r in ROBOTS}
    histories = {r: deque(maxlen=1500) for r in ROBOTS}
    gt = TruthBuffer(native['GZ_PARTITION'])
    gt_history = {r: deque(maxlen=1500) for r in ROBOTS}
    # Keep one interpolated pose per *recorded* exposure, outside the mapper
    # input, not a long history of every simulator or conductor tick.
    eval_poses = {r: {} for r in ROBOTS}
    pending = {r: {'rgb': {}, 'depth': {}} for r in ROBOTS}
    calib, start, last_cmd, last_saved, disk = {}, None, -1, -1, 0
    with ExitStack() as stack:
        def launch(name, argv, pipes):
            log = stack.enter_context((out/(name+'.log')).open('wb'))
            p = subprocess.Popen(argv, env=native, stdin=subprocess.PIPE if pipes else subprocess.DEVNULL,
                                 stdout=subprocess.PIPE if pipes else log, stderr=log, start_new_session=True)
            children.append((name,p))
            if pipes:
                threading.Thread(target=reader,args=(name,p.stdout),daemon=True).start()
            return p
        try:
            for name in (*ROBOTS, 'evaluation'):
                procs[name] = launch(name,[str(helper),name],True)
            launch('gazebo',[gz,'sim','--force-version','8','-s','-r','-v','3','--seed','2026',str(generated)],False)
            deadline = time.monotonic() + (1800 if whole else 100)
            last_phase = None
            while (route.data['status'] != 'completed' if whole else len(rows[ROBOTS[0]]) < frames):
                if time.monotonic() >= deadline: raise TimeoutError('Capture deadline exceeded before route completion')
                for name,p in children:
                    if p.poll() is not None: raise RuntimeError(f'{name} exited with {p.returncode}; see {out}/{name}.log')
                try: name,line = q.get(timeout=.25)
                except queue.Empty: continue
                pkt = json.loads(line); kind, val = pkt['kind'], pkt['message']
                if name == 'evaluation':
                    if gt.consume(pkt) and kind in ROBOTS:
                        s = gt.robots[kind][-1]
                        gt_history[kind].append((s['stamp_ns'],np.array(s['T_world_base'])))
                    if not gt.valid: raise ValueError(gt.error)
                elif kind == 'clock':
                    now = timestamp(val['sim'])
                    if now-last_cmd>=70_000_000:
                        cmds = {r:(0.,0.) for r in ROBOTS}
                        if whole and start is not None and all(gt.robots.values()):
                            stamp, poses = poses_now(gt.snapshot(), native['GZ_PARTITION'], time.time())
                            cmds = route.step(stamp, poses, time.monotonic())
                            phase = route.data.get('phase_id')
                            if phase != last_phase:
                                print(f'{phase} · {len(rows[ROBOTS[0]])} paired captures', flush=True)
                                last_phase = phase
                        for r in ROBOTS:
                            v,w = cmds[r] if whole or start is None else command(r, (now-start)/1e9, profile)
                            procs[r].stdin.write(f'{v} {w}\n'.encode())
                            procs[r].stdin.flush()
                        last_cmd=now
                elif kind == 'odom':
                    histories[name].append((stamp_ns(val),np.array(matrix(val['pose']))))
                elif kind == 'info':
                    calib[name] = np.array(camera_calibration(val)['k']).reshape(3,3)
                elif kind in ('rgb','depth'):
                    slot=pending[name][kind]
                    slot[stamp_ns(val)] = val
                    while len(slot)>5: del slot[min(slot)]
                if len(calib)!=2: continue
                common = set.intersection(*(set(slot) for bank in pending.values() for slot in bank.values()))
                for tick in sorted(t for t in common if t>last_saved):
                    local = {r:associate(list(histories[r]),tick) for r in ROBOTS}
                    if any(T is None for T in local.values()): continue
                    if whole:
                        # Wait for the grading poses to bracket this capture;
                        # never substitute them for a missing sensor odometry.
                        independent = {r:associate(list(gt_history[r])[-75:],tick) for r in ROBOTS}
                        if any(T is None for T in independent.values()): continue
                        for r in ROBOTS: eval_poses[r][tick] = independent[r]
                    if start is None: start=tick
                    for r in ROBOTS:
                        _,rgb_jpeg = encode_rgb(pending[r]['rgb'][tick],robot=r)
                        _,depth_png = encode_depth(pending[r]['depth'][tick],robot=r)
                        bgr=cv2.imdecode(np.frombuffer(rgb_jpeg,np.uint8),cv2.IMREAD_COLOR)
                        depth=cv2.imdecode(np.frombuffer(depth_png[12:],np.uint8),cv2.IMREAD_UNCHANGED).astype(np.float32)*.001
                        rel=f'{r}/{tick}.npz'
                        np.savez_compressed(out/rel,bgr=bgr,depth=depth,K=calib[r],
                                            T_local_camera=local[r]@base_camera[r],stamp_ns=np.int64(tick))
                        disk+=(out/rel).stat().st_size
                        if disk>(2304*1024**2 if whole else MAX_DISK): raise RuntimeError('Capture byte limit exceeded')
                        rows[r].append(dict(stamp_ns=tick,path=rel))
                    last_saved=tick
                    for bank in pending.values():
                        for slot in bank.values():
                            for t in list(slot):
                                if t<=tick: del slot[t]
                    if not whole and len(rows[ROBOTS[0]])>=frames: break
            # Collect a bracketing independent evaluation pose after the final exposure if needed.
            until=time.monotonic()+3.
            while min((h[-1][0] if h else -1) for h in gt_history.values())<last_saved and time.monotonic()<until:
                try: name,line=q.get(timeout=.2)
                except queue.Empty: continue
                if name!='evaluation': continue
                pkt=json.loads(line); k=pkt['kind']
                if gt.consume(pkt) and k in ROBOTS:
                    s=gt.robots[k][-1]; gt_history[k].append((s['stamp_ns'],np.array(s['T_world_base'])))
        finally:
            closing.set()
            stop_owned(children,grace=2.)
            for p in procs.values():
                try: p.stdin.close()
                except BrokenPipeError: pass
                p.stdout.close()
    print(f'Captured {len(rows[ROBOTS[0]])} synchronized pairs; isolated Gazebo stopped. Labeling…',flush=True)
    truth = ObjectTruth.from_sdf(source,physical_surfaces=True,layout=layout)
    for r in ROBOTS:
        for row in rows[r]:
            tick=row['stamp_ns']
            T=eval_poses[r][tick] if whole else associate(list(gt_history[r]),tick)
            if T is None: raise RuntimeError(f'No capture-time independent truth for {r} at {tick}')
            with np.load(out/row['path'], allow_pickle=False) as inp:
                labels=truth.label(inp['depth'],inp['K'],T@base_camera[r],stride=STRIDE)
            np.savez_compressed(out/'evaluation'/row['path'],T_world_camera=T@base_camera[r],labels=labels.astype(np.int16))
    room='office' if layout=='office' else 'pump' if profile=='redesign-pump' else 'atrium'
    payload=dict(schema=1,scene=source.as_posix(),world_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                 mode='isolated_gazebo_whole_maze' if whole else f'isolated_gazebo_{room}_micro_route',seed=2026,origin_ns=start,
                 route_profile=profile,starts=starts,robots=rows,T_base_camera={r:t.tolist() for r,t in base_camera.items()},
                 local_pose_source='interpolated native wheel odom @ calibrated base-from-optical; not Gazebo truth or scan SLAM',
                 evaluation=dict(stride=STRIDE,instances=truth.instances,pose_source='interpolated independent model pose'),
                 units=dict(depth='axial metres, invalid=0',stamp_ns='simulation nanoseconds'), color='BGR/JPEG Q90')
    if whole:
        (out/'evaluation'/'route.json').write_text(json.dumps(route.data,indent=2,allow_nan=False))
        payload['route_sha256'] = scene['benchmark']['route_sha256']
        payload['evaluation']['route'] = 'evaluation/route.json'
    (out/'manifest.json').write_text(json.dumps(payload,indent=2,allow_nan=False))
    return payload


if __name__ == '__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--world',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--frames',type=int,default=32)
    p.add_argument('--profile',choices=(*ROUTE_STARTS,'whole-maze'),default='reference',
                   help='whole-maze follows the original benchmark to completion, ignoring --frames')
    args=p.parse_args()
    signal.signal(signal.SIGTERM,lambda *_:sys.exit(143))
    data=record(args.world,args.out,args.frames,args.profile)
    print(args.out/'manifest.json', {r:len(v) for r,v in data['robots'].items()})

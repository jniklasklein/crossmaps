#!/usr/bin/env python3
"""Drive fixed, collision-checked routes in the *local simulation only*.

Ground truth goes to the experiment conductor, never the mapping pipeline.
This is privileged route following for comparable captures, not a navigation
score. The per-run report is an atomic bounded snapshot, not a growing log.
"""
import argparse
import http.client
import json
import math
import os
from pathlib import Path
import re
import signal
import sys
import time

from run import validate_simulation_config
from teleop import check_control_graph

ROBOTS = {'rover_a': 80, 'rover_b': 81}
KINDS = {'alias_negative', 'separate_start', 'transit', 'rendezvous'}
POS_TOL, YAW_TOL = .10, .08
MAX_V, MAX_W = .26, .55  # Inside existing bridge limits (.35 m/s and .7 rad/s).
STOP = (0., 0.)


def number(x):
    return type(x) in (float, int) and math.isfinite(x)


def validate_plan(plan):
    if (not isinstance(plan, dict) or not isinstance(plan.get('id'), str)
            or not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', plan['id'])):
        raise ValueError('Missing benchmark scenario identity')
    phases = plan.get('phases')
    if not isinstance(phases, list) or not 1 <= len(phases) <= 32:
        raise ValueError('Expected 1–32 benchmark phases')
    ids = set()
    for phase in phases:
        pid = phase.get('id') if isinstance(phase, dict) else None
        if not isinstance(pid, str) or not re.fullmatch(r'[a-z0-9_-]{1,64}', pid) or pid in ids:
            raise ValueError('Invalid/duplicate phase identity')
        ids.add(pid)
        if phase.get('kind') not in KINDS or not number(phase.get('dwell_s')) or not 0 <= phase['dwell_s'] <= 300:
            raise ValueError('Invalid benchmark phase kind or dwell duration')
        if 'place_id' in phase and (not isinstance(phase['place_id'], str)
                                    or not re.fullmatch(r'[a-z0-9_-]{1,64}', phase['place_id'])):
            raise ValueError('Invalid benchmark place identity')
        routes = phase.get('routes')
        if not isinstance(routes, dict) or set(routes) != set(ROBOTS):
            raise ValueError('Every phase must specify both rover routes')
        for points in routes.values():
            if not isinstance(points, list) or not 1 <= len(points) <= 32:
                raise ValueError('Expected 1–32 waypoints per rover and phase')
            for point in points:
                if (not isinstance(point, (list, tuple)) or len(point) != 3 or not all(number(x) for x in point)
                        or max(abs(point[0]), abs(point[1])) > 100 or abs(point[2]) > math.tau):
                    raise ValueError('Invalid or out-of-bounds world waypoint (x, y, yaw radians)')
    return plan


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def control(pose, goal):
    dx, dy = goal[0]-pose[0], goal[1]-pose[1]
    distance = math.hypot(dx, dy)
    at_point = distance <= POS_TOL
    heading = wrap((goal[2] if at_point else math.atan2(dy, dx))-pose[2])
    if at_point and abs(heading) <= YAW_TOL:
        return STOP, True
    speed = min(MAX_V, distance*.70) if not at_point and abs(heading) < .27 else 0.
    return (speed, max(-MAX_W, min(MAX_W, .95*heading))), False


class Route:
    def __init__(self, plan, run_id):
        self.plan = validate_plan(plan)
        self.phase = 0
        self.indices = dict.fromkeys(ROBOTS, 0)
        self.phase_start = self.last_stamp = None
        self.data = dict(schema=1, run_id=run_id, scenario_id=plan['id'], status='waiting',
                         reason='Waiting for both live cameras, exclusive controls and simulator truth',
                         phase_id=None, windows=[], finished_monotonic_s=None,
                         position_tolerance_m=POS_TOL, yaw_tolerance_rad=YAW_TOL,
                         hold_guard_position_m=POS_TOL+.07, hold_guard_yaw_rad=YAW_TOL+.07)

    def finish(self, status, reason, monotonic=None):
        monotonic = time.monotonic() if monotonic is None else monotonic
        windows = self.data['windows']
        if windows and windows[-1]['end_ns'] is None:
            windows[-1].update(end_ns=self.last_stamp, end_monotonic_s=monotonic, completed=False)
        self.data.update(status=status, reason=reason, finished_monotonic_s=monotonic)

    def step(self, stamp, poses, monotonic):
        """Use a common conservative sim stamp. Only label a dwell after BOTH arrived."""
        commands = dict.fromkeys(ROBOTS, STOP)
        if self.data['status'] in ('completed', 'failed', 'cancelled'):
            return commands
        if self.last_stamp is not None and stamp < self.last_stamp:
            raise ValueError('Simulation time regressed; abort run')
        self.last_stamp = stamp
        phase = self.plan['phases'][self.phase]
        if self.phase_start is None:
            self.phase_start = stamp
            self.data.update(status='driving', reason='Following fixed simulation waypoints', phase_id=phase['id'])
        if stamp-self.phase_start > (300 + phase['dwell_s'])*1e9:
            raise TimeoutError(f"Waypoint/phase timeout: {phase['id']}")
        arrived = True
        for robot in ROBOTS:
            points, index = phase['routes'][robot], self.indices[robot]
            if index >= len(points):
                # A displaced rover must not artificially clock an overlap window.
                pos_error = math.dist(poses[robot][:2], points[-1][:2])
                yaw_error = abs(wrap(poses[robot][2]-points[-1][2]))
                if pos_error > POS_TOL+.07 or yaw_error > YAW_TOL+.07:
                    raise RuntimeError(f'{robot} displaced after arrival; phase invalid')
                if self.data['status'] != 'dwelling' and (pos_error > POS_TOL or yaw_error > YAW_TOL):
                    # One arrived first but rolled slightly before its partner.
                    self.indices[robot] -= 1
                    arrived = False
                continue
            cmd, reached = control(poses[robot], points[index])
            self.indices[robot] += int(reached)
            arrived &= self.indices[robot] == len(points)
            commands[robot] = cmd
        self.data['waypoints_reached'] = self.indices.copy()
        if not arrived:
            return commands
        windows = self.data['windows']
        if self.data['status'] != 'dwelling':
            windows.append(dict(id=phase['id'], kind=phase['kind'], start_ns=stamp, end_ns=None,
                                start_monotonic_s=monotonic, end_monotonic_s=None, completed=False,
                                arrival_xy_yaw={r:list(poses[r]) for r in ROBOTS}))
            if 'place_id' in phase:
                windows[-1]['place_id'] = phase['place_id']
            self.data.update(status='dwelling', reason='Both rovers at their declared observation poses')
        if stamp-windows[-1]['start_ns'] >= phase['dwell_s']*1e9:
            windows[-1].update(end_ns=stamp, end_monotonic_s=monotonic, completed=True)
            self.phase += 1
            if self.phase == len(self.plan['phases']):
                self.finish('completed', 'All phases completed; rovers parked', monotonic)
            else:
                self.phase_start = None
                self.indices = dict.fromkeys(ROBOTS, 0)
                self.data.update(status='driving', reason='Advancing to next phase',
                                 phase_id=self.plan['phases'][self.phase]['id'])
        return commands


def poses_now(data, run_id, now):
    if (data.get('run_id') != run_id or data.get('valid') is not True or data.get('schema') != 1
            or not number(data.get('updated_unix')) or not -.5 <= now-data['updated_unix'] <= 2.5):
        raise ValueError('Wrong, stale or invalid ground-truth run')
    stamps, poses = [], {}
    for robot in ROBOTS:
        received = data.get('last_received_unix', {}).get(robot)
        rows = data.get('robots', {}).get(robot, [])
        if not number(received) or not -.5 <= now-received <= 2.5 or not 1 <= len(rows) <= 300:
            raise ValueError(f'Missing or stale model pose for {robot}')
        row = rows[-1]
        stamp, mat = row['stamp_ns'], row['T_world_base']
        if (type(stamp) is not int or stamp < 0 or not isinstance(mat, list) or len(mat) != 4
                or any(len(r) != 4 or not all(number(x) for x in r) for r in mat)
                or mat[3] != [0.,0.,0.,1.] or not .8 <= mat[2][2] <= 1.01):
            raise ValueError('Invalid/non-upright model pose')
        stamps.append(stamp)
        poses[robot] = (mat[0][3], mat[1][3], math.atan2(mat[1][0], mat[0][0]))
    if max(stamps)-min(stamps) > .3e9:
        raise ValueError('Simulator model sample times disagree')
    if math.dist(poses['rover_a'][:2], poses['rover_b'][:2]) < .45:
        raise ValueError('Rover separation guard stopped the run')
    return max(stamps), poses


def read_small(path, limit):
    with path.open('rb') as stream:
        payload = stream.read(limit+1)
    if len(payload) > limit:
        raise ValueError('Oversized benchmark input')
    return json.loads(payload)


def save(path, route):
    temporary = path.with_suffix('.json.tmp')
    temporary.write_text(json.dumps(dict(route.data, updated_unix=time.time()), allow_nan=False))
    temporary.replace(path)


def ready(state, run_id):
    """Independent of matching success: wait for live cameras, not a correct map."""
    return (state.get('mode') == 'live' and state.get('central_domain') == 82 and
            (state.get('simulation_evaluation') or {}).get('run_id') == run_id and
            {r.get('robot_id'):r.get('domain') for r in state.get('robots', [])
             if number(r.get('frame_age_s')) and 0 <= r['frame_age_s'] < 5} == ROBOTS)


def coordinator_ready(run_id):
    connection = http.client.HTTPConnection('127.0.0.1', 8767, timeout=3.)
    try:
        connection.request('GET', '/api/state')
        response = connection.getresponse()
        if response.status != 200:
            return False
        state = json.loads(response.read(4*1024*1024+1))
        if not ready(state, run_id):
            return False
        storage = state.get('storage') or {}
        managed, limit = storage.get('managed_runs'), storage.get('max_runs')
        if type(managed) is not int or type(limit) is not int:
            raise RuntimeError('Waiting for the live recording inventory before driving')
        if managed > limit:
            raise RuntimeError(f'No recording slot ({managed}/{limit}). Open Storage & maps before driving.')
        return True
    except (OSError, ValueError, http.client.HTTPException):
        return False
    finally:
        connection.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scene', required=True, type=Path)
    parser.add_argument('--execute', action='store_true', help='Permit bounded motion in this local simulation')
    args = parser.parse_args(argv)
    scene_path = args.scene.resolve()
    scene = read_small(scene_path, 4*1024*1024)
    plan = validate_plan(scene.get('benchmark'))
    if not args.execute:
        print(json.dumps(plan, indent=2))
        return 0
    logs = scene_path.parent.parent
    if (scene_path.name != 'scene.json' or scene_path.parent.name != 'world'
            or logs.parent != Path(__file__).resolve().parent/'.runtime'
            or os.environ.get('GZ_PARTITION') != f'crossmaps_sim_{os.getuid()}'
            or os.environ.get('ROS_LOCALHOST_ONLY') != '1'):
        raise RuntimeError('Use only the isolated simulator launcher with a freshly generated benchmark world')
    validate_simulation_config()
    import rclpy
    from rclpy.context import Context
    from rclpy.signals import SignalHandlerOptions
    from geometry_msgs.msg import Twist

    run_id = logs.name
    route = Route(plan, run_id)
    path = logs / 'route.json'
    with path.open('x'):
        pass  # One execution per run. Never overwrite another conductor's history.
    contexts, nodes, pubs = [], {}, {}
    stopped = False
    def stop(*_):
        nonlocal stopped
        stopped = True
    handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
    def publish(robot, command):
        msg = Twist()
        msg.linear.x, msg.angular.z = command
        pubs[robot].publish(msg)
    try:
        save(path, route)
        for robot, domain in ROBOTS.items():
            ctx = Context()
            rclpy.init(context=ctx, args=[], domain_id=domain,
                       signal_handler_options=SignalHandlerOptions.NO)
            contexts.append(ctx)
            nodes[robot] = rclpy.create_node('crossmaps_sim_benchmark_'+robot, context=ctx)
        warmup_end = time.monotonic()+180
        next_poll = last_report = next_graph = 0.
        reason = 'Waiting for ROS graph'
        while not stopped:
            now = time.monotonic()
            if now > warmup_end:
                raise TimeoutError(f'Benchmark warm-up timed out: {reason}')
            if now >= next_poll:
                next_poll = now + 1.
                try:
                    for robot, node in nodes.items():
                        check_control_graph(node, robot)
                    poses_now(read_small(logs/'truth.json', 2*1024*1024), run_id, time.time())
                    if coordinator_ready(run_id):
                        break
                    reason = 'Waiting for both live dashboard cameras in this evaluation run'
                except (OSError, ValueError, RuntimeError) as exc:
                    reason = str(exc)
                route.data['reason'] = reason
                save(path, route)
            time.sleep(.1)
        if not stopped:
            for robot, node in nodes.items():
                check_control_graph(node, robot)
                pubs[robot] = node.create_publisher(Twist, '/cmd_vel', 1)
        previous_stamps = {}
        armed = time.monotonic()
        last_advance, last_sim, last_file = armed, None, None
        while not stopped and route.data['status'] != 'completed':
            now = time.monotonic()
            if now-armed > 3600:
                raise TimeoutError('Route exceeded one hour wall time')
            if now >= next_graph:
                for robot, node in nodes.items():
                    check_control_graph(node, robot, own_publisher=True)
                next_graph = now+1.
            truth_path = logs/'truth.json'
            mark = truth_path.stat().st_mtime_ns
            if mark != last_file:
                truth = read_small(truth_path, 2*1024*1024)
                last_file = mark
            stamp, poses = poses_now(truth, run_id, time.time())
            for robot in ROBOTS:
                tick = truth['robots'][robot][-1]['stamp_ns']
                if tick < previous_stamps.get(robot, -1):
                    raise ValueError('Rover simulation timestamps regressed')
                previous_stamps[robot] = tick
            if stamp != last_sim:
                last_sim, last_advance = stamp, now
            if now-last_advance > 3:
                raise RuntimeError('Simulation clock stalled')
            before = route.data['status'], route.data['phase_id'], len(route.data['windows'])
            commands = route.step(stamp, poses, now)
            for robot, command in commands.items():
                publish(robot, command)
            if now-last_report >= 1 or before != (route.data['status'], route.data['phase_id'], len(route.data['windows'])):
                save(path, route)
                last_report = now
            time.sleep(.075)
        if stopped:
            route.finish('cancelled', 'Run stopped before the route completed')
    except Exception as exc:
        route.finish('failed', str(exc)[:400])
        print('Benchmark route failed:', exc, file=sys.stderr, flush=True)
    finally:
        try:
            for _ in range(3):
                for robot in pubs:
                    try:
                        publish(robot, STOP)
                    except Exception:
                        pass  # Existing independent bridge deadman expires within 0.5 s.
                time.sleep(.03)
            save(path, route)
        finally:
            for node in nodes.values():
                node.destroy_node()
            for ctx in contexts:
                if ctx.ok():
                    ctx.shutdown()
            for signum, handler in handlers.items():
                signal.signal(signum, handler)
    return int(route.data['status'] == 'failed')


if __name__ == '__main__':
    raise SystemExit(main())

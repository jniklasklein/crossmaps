#!/usr/bin/env python3
"""Supervise the isolated Gazebo + two ROS bridges + CrossMaps experiment."""
from __future__ import annotations
import argparse
import datetime
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
APP = ROOT / "crossmaps_dino_experimental"
CONFIG = APP / "config/collaborative_gazebo.json"
if str(APP) not in sys.path:
    sys.path.append(str(APP))
from collab_log_budget import ScopedLogBudget


def ros_python():
    override = os.environ.get("CROSSMAPS_ROS_PYTHON")
    candidates = [override] if override else [str(Path.home() / "miniforge3/envs/ros_humble_env/bin/python3"), sys.executable]
    for executable in candidates:
        if executable and Path(executable).is_file():
            try:
                result = subprocess.run([executable, "-c", "import rclpy, cv2, numpy, tf2_ros"], capture_output=True, timeout=20)
            except (OSError, subprocess.TimeoutExpired):
                continue
            if result.returncode == 0:
                return executable
    raise RuntimeError("ROS Python not found. Activate ros_humble_env or set CROSSMAPS_ROS_PYTHON.")


def environments(python, logs):
    common = dict(os.environ)
    for name in ("ROS_DOMAIN_ID", "CYCLONEDDS_URI", "ROS_DISCOVERY_SERVER", "FASTRTPS_DEFAULT_PROFILES_FILE",
                 "FASTDDS_DEFAULT_PROFILES_FILE", "GZ_DISCOVERY_SERVER", "IGN_PARTITION", "GZ_PARTITION",
                 "PYTHONPATH", "DYLD_LIBRARY_PATH", "DYLD_FALLBACK_LIBRARY_PATH", "QT_PLUGIN_PATH",
                 "ROS_STATIC_PEERS", "ROS_SUPER_CLIENT"):
        common.pop(name, None)
    common.update(ROS_LOCALHOST_ONLY="1", ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
                  RMW_IMPLEMENTATION="rmw_cyclonedds_cpp", GZ_IP="127.0.0.1",
                  GZ_PARTITION=f"crossmaps_sim_{os.getuid()}", ROS_LOG_DIR=str(logs / "ros"))
    native = dict(common)
    native["PATH"] = "/opt/homebrew/bin:/opt/homebrew/opt/ruby/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
    ros = dict(common)
    ros["PATH"] = str(Path(python).parent) + ":" + native["PATH"]
    return native, ros


def apply_environment(environment):
    """Replace, not merge: removed DDS overrides must not survive in CLI tools."""
    os.environ.clear()
    os.environ.update(environment)


def validate_simulation_config(path=CONFIG):
    """Fail closed if this fixed-purpose launcher is pointed at physical domains."""
    config = json.loads(Path(path).read_text())
    robots = config.get('robots', [])
    if (len(robots) != 2 or {r.get('id'): r.get('domain') for r in robots} != {'rover_a': 80, 'rover_b': 81}
            or config.get('central_domain') != 82
            or config.get('dashboard') != {'host': '127.0.0.1', 'port': 8767}
            or config.get('input', {}).get('use_sim_time') is not True
            or any(r.get('camera_relay', {}).get('mode', 'off') != 'off' or
                   r.get('rgb_compressed', True) is not True or r.get('depth_compressed', True) is not True for r in robots)):
        raise RuntimeError('Simulation config must use rover_a/80, rover_b/81, central/82, localhost:8767, '
                           'simulation time, compressed cameras and no SSH relay; refusing to launch.')
    return config


def stop_owned(children, grace=12.):
    """Terminate owned process groups, including helpers of an already-dead leader."""
    inaccessible = set()

    def signal_group(process, sig):
        if process.pid in inaccessible:
            return False
        try:
            os.killpg(process.pid, sig)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            # macOS may retain protected helpers in a process group. Never let
            # one inaccessible group prevent cleanup of all other owned groups,
            # nor broaden the target to matching names or unrelated processes.
            inaccessible.add(process.pid)
            print(f'Warning: cannot signal process group {process.pid} (permission denied); '
                  'its remaining members could not be verified. Continuing other cleanup.', file=sys.stderr)
            return False

    def alive():
        live = []
        for name, process in children:
            process.poll()  # reap exited group leaders before checking descendants
            if signal_group(process, 0):
                live.append((name, process))
        return live

    for sig, timeout in ((signal.SIGINT, grace), (signal.SIGTERM, 3.), (signal.SIGKILL, 3.)):
        remaining = alive()
        if not remaining:
            break
        for _, process in reversed(remaining):
            signal_group(process, sig)  # ProcessLookupError is a normal exit race.
        deadline = time.monotonic() + timeout
        while alive() and time.monotonic() < deadline:
            time.sleep(.05)
    for name, process in children:
        try:
            process.wait(timeout=.1)
        except subprocess.TimeoutExpired:
            print(f'Warning: {name} is still running after cleanup; inspect PID {process.pid}.', file=sys.stderr)


def run_bounded(command, environment, timeout):
    """Bound setup commands and clean up compiler descendants on timeout/Ctrl-C."""
    process = subprocess.Popen(command, env=environment, start_new_session=True)
    try:
        code = process.wait(timeout=timeout)
        if code:
            raise subprocess.CalledProcessError(code, command)
    finally:
        stop_owned([(str(command[0]), process)], grace=1.)


def source_ready(path, robot, domain, pid):
    """Read current bridge health, not merely a file left by an earlier frame."""
    try:
        health = json.loads(Path(path).read_text())
        if not isinstance(health, dict) or not isinstance(health.get('advancing_age_s'), dict):
            return False
        age = time.time() - float(health['updated_unix'])
        advances = health['advancing_age_s']
        return (health.get('ready') is True and health.get('robot') == robot
                and health.get('domain') == domain and health.get('pid') == pid
                and math.isfinite(age) and -.5 <= age <= 10.
                and all(isinstance(advances.get(key), (int, float)) and 0 <= advances[key] < 5.
                        for key in ('clock', 'odom', 'rgb', 'depth', 'scan')))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def navigation_ready(path, robot, domain, pid):
    try:
        health = json.loads(Path(path).read_text())
        age = time.time() - float(health['updated_unix'])
        return (health.get('ready') is True and health.get('robot') == robot
                and health.get('domain') == domain and health.get('pid') == pid
                and math.isfinite(age) and -.5 <= age <= 10.)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def final_score(recording, tag, *, completed_only=False):
    try:
        evaluation = json.loads((recording/'evidence/evaluation.json').read_text())
        if completed_only and (evaluation.get('run_id') != tag or evaluation.get('status') != 'ready'
                               or evaluation.get('terminal_sample') is not True or evaluation.get('entity_sample_error')):
            return False
        report = evaluation['benchmark']
        return (report.get('run_id') == tag and
                report.get('status') in (('completed',) if completed_only else ('completed', 'failed', 'cancelled')))
    except (OSError, ValueError, TypeError, KeyError):
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--no-gui", action="store_true", help="Camera rendering stays enabled; omit Gazebo's editor window")
    parser.add_argument("--sensors-only", action="store_true", help="Run cameras/physics/ROS without learned perception")
    parser.add_argument("--render-engine", choices=("ogre", "ogre2"), default="ogre2", help="Native macOS uses Ogre 2 with Metal")
    parser.add_argument("--duration", type=float, help="Stop all owned processes after N seconds of running")
    parser.add_argument("--check", action="store_true", help="Check dependencies without launching")
    parser.add_argument("--skip-build", action="store_true", help="Use the existing compiled Gazebo helper")
    parser.add_argument("--sensor-profile", choices=("clean", "noisy"), default="clean",
                        help="Clean baseline or deterministic uncalibrated sensor-noise stress test")
    parser.add_argument("--noise-seed", type=int, default=2026)
    parser.add_argument("--benchmark", action="store_true", help="Run an automatic two-rover experiment")
    parser.add_argument("--course", choices=("maze", "twin-rooms"),
                        help="Scripted course; the Finder launcher selects maze. Bare --benchmark retains the historical twins.")
    parser.add_argument("--maze-furnishings", choices=("original", "detailed"),
                        help="Maze only: original rooms or detailed low furniture (default); route is selected separately.")
    from maze_world import ROUTE_VARIANTS
    parser.add_argument("--maze-route", choices=ROUTE_VARIANTS,
                        help="Maze only: single stop, two-view (default), parallel-view, or atrium-revisit with a controlled absence and return.")
    parser.add_argument("--local-pose", choices=("wheel", "scan"),
                        help="Source of local camera poses: wheel odometry or independent per-rover laser SLAM")
    parser.add_argument("--local-only", action="store_true",
                        help="Measure local mapping with automatic cross-rover merges disabled")
    parser.add_argument("--appearance", choices=("text-and-paint", "paint-only", "text-only", "identical", "distinct"),
                        help="Twin-room appearance treatment; benchmark default: text-and-paint (geometry stays fixed)")
    parser.add_argument("--retrieval-mode", choices=("multicue", "geometry", "content", "global",
                        "segments", "objects", "graph", "hybrid", "hybrid-diverse",
                        "hybrid-discriminate"), default="multicue",
                        help="Benchmark candidate cues; RGB-D verification remains unchanged")
    parser.add_argument("--perspective-checks", action=argparse.BooleanOptionalAction, default=False,
                        help="Benchmark treatment: enable calibrated perspective proposals on at most one in three checked pairs")
    parser.add_argument("--witness-search", action=argparse.BooleanOptionalAction, default=False,
                        help="Benchmark treatment: spend an existing check on a predicted overlapping independent viewpoint")
    parser.add_argument("--entity-view-diversity", action=argparse.BooleanOptionalAction, default=False,
                        help="Benchmark treatment: retain viewpoint-diverse entity evidence for cross-rover linking")
    parser.add_argument("--furnishing-identity", action=argparse.BooleanOptionalAction, default=None,
                        help="Benchmark: enable/disable additional local RGB-D masks, tracks, and camera-pair verification (defaults to the Gazebo profile)")
    parser.add_argument("--rendezvous-registration", action=argparse.BooleanOptionalAction, default=None,
                        help="Benchmark: refine already connected camera poses with independently revalidated local RGB-D loops")
    parser.add_argument("--local-surface-boundaries", action=argparse.BooleanOptionalAction, default=None,
                        help="Benchmark: reject conflicting measured surface ownership before local fusion (maze default: on)")
    parser.add_argument("--record-camera-ownership", action=argparse.BooleanOptionalAction, default=None,
                        help="Archive capture-time local ownership for camera replay when space permits (maze default: on)")
    parser.add_argument("--structural-floor", action=argparse.BooleanOptionalAction, default=None,
                        help="Benchmark: track connected floor regions against the calibrated footprint (maze default: on)")
    parser.add_argument("--structural-walls", action=argparse.BooleanOptionalAction, default=None,
                        help="Benchmark: match observed wall faces across registered captures (maze default: on)")
    parser.add_argument("--compact-part-links", action=argparse.BooleanOptionalAction, default=None,
                        help="Benchmark: track and verify extra compact foreground regions (maze default: on)")
    parser.add_argument("--scene-identity-repairs", action=argparse.BooleanOptionalAction, default=None,
                        help="Resolve independently reobserved source IDs for scene graphs and confirmed shared overlays (maze default: on)")
    parser.add_argument("--object-residual-guard", action=argparse.BooleanOptionalAction, default=None,
                        help="Withhold RGB-D links when both views consistently disagree about measured surfaces (maze default: on)")
    parser.add_argument("--compact-reacquisition", action=argparse.BooleanOptionalAction, default=None,
                        help="Benchmark: reacquire measured observations of mature compact IDs (maze default: on; requires compact parts)")
    parser.add_argument("--contrast-witnesses", action="store_true",
                        help="Benchmark: add measured negative evidence between nearby separated surfaces (default: off)")
    parser.add_argument("--measured-part-recall", action="store_true",
                        help="Benchmark: recognize previously certified parts from fresh measured silhouettes, including without their neighbors (enables contrast witnesses)")
    parser.add_argument("--local-object-recovery", action="store_true",
                        help="Benchmark: separate measured local object recovery preview. No change to native map or peer matching.")
    parser.add_argument("--arbitrate-local-parts", action="store_true",
                        help="Simulation benchmark only: arbitrate competing names on measured local samples (implies --local-object-recovery).")
    parser.add_argument("--encounter-local-constraints", action="store_true",
                        help="Benchmark: test a separate, independently verified RGB-D constraint at a later meeting (default: off)")
    parser.add_argument("--encounter-strict-retry", action="store_true",
                        help="Benchmark: allow a bounded stronger visual recheck of a weak rendezvous fit (requires --encounter-local-constraints)")
    parser.add_argument("--material-contradiction-veto", action="store_true",
                        help="Benchmark: reject a geometric match when two measured surface colors contradict each other across cameras (default: off)")
    parser.add_argument("--compute-path", choices=("stock","crops"), default="stock",
                        help="Benchmark: use equivalent fast MobileCLIP crop preparation. No change to model cadence.")
    parser.add_argument("--registered-held-view", action=argparse.BooleanOptionalAction, default=None,
                        help="Benchmark: corroborate a single object capture through an accepted direct RGB-D loop and a moved peer (maze default: on)")
    parser.add_argument("--exit-after-route", action="store_true",
                        help="Stop the stack after the scored route ends (for repeated trials)")
    parser.add_argument("--measured-part-replay", action="store_true",help="Optional post-route measured-part experiment; no live entity or camera changes")
    parser.add_argument("--boundary-evaluation", action=argparse.BooleanOptionalAction,default=False,
                        help="Compare original vs multiview boundaries after a completed collaborative maze (requires exact recorded camera masks)")
    parser.add_argument("--scene-entity-replay", action=argparse.BooleanOptionalAction,default=False,
                        help="Also score dense objects, physical walls and floor IDs after a completed maze (simulation-only)")
    parser.add_argument("--open-dashboard", action="store_true", help="Open the local dashboard when available (macOS)")
    parser.add_argument("--camera-width", type=int, choices=(640, 960, 1280), default=960,
                        help="16:9 camera render width; 640 is lighter, 1280 shows more detail")
    parser.add_argument("--nav2", action="store_true", help="Start laser SLAM and Nav2 for both simulated rovers")
    parser.add_argument("--rviz", choices=("none", "rover_a", "rover_b", "both"), default="none",
                        help="Open Nav2 click-to-drive windows (requires --nav2)")
    args = parser.parse_args()
    if args.local_object_recovery and not args.benchmark:
        parser.error('--local-object-recovery requires --benchmark')
    if args.arbitrate_local_parts and not args.benchmark:
        parser.error('--arbitrate-local-parts requires --benchmark')
    if args.encounter_strict_retry and not args.encounter_local_constraints:
        parser.error('--encounter-strict-retry requires --encounter-local-constraints')
    if (args.contrast_witnesses or args.measured_part_recall or args.encounter_local_constraints or args.material_contradiction_veto or args.compute_path!="stock") and not args.benchmark:
        parser.error('--contrast-witnesses / --measured-part-recall / --encounter-local-constraints / --material-contradiction-veto / --compute-path require --benchmark')
    if args.compact_reacquisition is not None and not args.benchmark:
        parser.error('--[no-]compact-reacquisition requires --benchmark')
    if args.registered_held_view is not None and not args.benchmark:
        parser.error('--[no-]registered-held-view requires --benchmark')
    if not args.benchmark and (args.course or args.local_pose or args.local_only):
        parser.error('--course, --local-pose and --local-only require --benchmark')
    if (args.perspective_checks or args.witness_search or args.entity_view_diversity or args.furnishing_identity is not None
            or any(value is not None for value in (args.rendezvous_registration,args.local_surface_boundaries,
                args.record_camera_ownership,args.structural_floor,args.structural_walls,args.compact_part_links,
                args.scene_identity_repairs,args.object_residual_guard))) and not args.benchmark:
        parser.error('The requested experimental treatment requires --benchmark')
    args.course = args.course or ("twin-rooms" if args.benchmark else "lab")
    if args.measured_part_replay and (args.course!='maze' or not args.benchmark or args.sensors_only):
        parser.error('--measured-part-replay requires a coordinated maze benchmark')
    if args.boundary_evaluation and (args.course!='maze' or not args.benchmark):
        parser.error('--boundary-evaluation requires a maze benchmark')
    if args.course != "maze" and (args.maze_furnishings or args.maze_route):
        parser.error("--maze-furnishings and --maze-route require --benchmark --course maze")
    if args.course == "maze" and args.appearance is not None:
        parser.error('--appearance is a twin-room treatment; the maze has distinct permanent landmarks')
    if args.appearance is None:
        args.appearance = "text-and-paint" if args.course == "twin-rooms" else "distinct"
    args.local_pose = args.local_pose or ("scan" if args.course == "maze" else "wheel")
    if args.duration is not None and (not math.isfinite(args.duration) or args.duration <= 0):
        parser.error("--duration must be finite and positive")
    if args.rviz != 'none' and not args.nav2:
        parser.error('--rviz requires --nav2')
    if args.benchmark and (args.nav2 or args.sensors_only):
        parser.error('--benchmark owns simulated motion and requires CrossMaps; omit --nav2 / --sensors-only')
    if not args.benchmark and (args.appearance != 'distinct' or args.retrieval_mode != 'multicue' or args.exit_after_route):
        parser.error('Experiment controls require --benchmark')
    if not 0 <= args.noise_seed <= 2147483647:
        parser.error('--noise-seed must be in [0,2147483647]')
    if args.check:
        return prepare(args)
    from sim_control import owner
    with owner(HERE/'.runtime'):
        return prepare(args)


def prepare(args):
    validate_simulation_config()
    python = ros_python()
    tag = datetime.datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{os.getpid()}"
    logs = HERE / ".runtime" / tag
    native, ros = environments(python, logs)
    gz = shutil.which("gz", path=native["PATH"])
    cmake = shutil.which("cmake", path=native["PATH"])
    if not gz or not cmake:
        raise RuntimeError("Install Gazebo first: brew tap osrf/simulation && brew trust osrf/simulation && brew install gz-harmonic")
    print(f"ROS Python: {python}\nGazebo: {gz}\nDomains: 80 / 81 (loopback only); central: 82", flush=True)
    def check_config(path):
        run_bounded([python, str(APP / "crossmaps_collaborative.py"), "--config", str(path), "--check"], ros, 120.)
    if getattr(args, 'benchmark', False):
        from benchmark_manifest import coordinator_config
        # Check the real arm (including each camera's map/odom frame), without
        # generating a scene or consuming a managed recording slot.
        with tempfile.TemporaryDirectory(prefix='crossmaps-sim-config-') as scratch:
            profile = Path(scratch)/'config.json'
            profile.write_text(json.dumps(coordinator_config(args, CONFIG)))
            validate_simulation_config(profile)
            check_config(profile)
    else:
        check_config(CONFIG)
    if getattr(args, 'local_pose', 'wheel') == 'scan':
        run_bounded([python, str(HERE / 'navigation.py'), '--slam-only', '--check'], ros, 60.)
    elif args.nav2:
        run_bounded([python, str(HERE / 'navigation.py'), '--check'], ros, 60.)
    if args.check:
        return 0
    return launch(args, python, logs, native, ros, gz, cmake)


def launch(args, python, logs, native, ros, gz, cmake):
    if not args.sensors_only:
        with socket.socket() as probe:
            # Match the HTTP server: permit an immediate restart after old
            # connections enter TIME_WAIT, while an active listener still fails.
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            probe.bind(("127.0.0.1", 8767))
    logs.mkdir()
    print(f"Logs: {logs}", flush=True)
    helper = HERE / ".build/gz_capture"
    if not args.skip_build:
        for cmd in ([cmake, "-S", str(HERE), "-B", str(HERE / ".build"), "-DCMAKE_BUILD_TYPE=Release", "-DCMAKE_PREFIX_PATH=/opt/homebrew"],
                    [cmake, "--build", str(HERE / ".build"), "-j", "4"]):
            run_bounded(cmd, native, 600.)
    if not helper.is_file():
        raise RuntimeError("Gazebo bridge helper is missing; run without --skip-build")
    from generate_world import build
    benchmark = getattr(args, 'benchmark', False)
    course = getattr(args, 'course', 'twin-rooms')
    scan_pose = benchmark and getattr(args, 'local_pose', 'wheel') == 'scan'
    options = dict(scenario='maze' if course == 'maze' else 'benchmark', appearance=args.appearance) if benchmark else {}
    if benchmark and course == 'maze':
        options.update(maze_furnishings=getattr(args, 'maze_furnishings', None), maze_route=getattr(args, 'maze_route', None))
    world = build(logs / "world", render_engine=args.render_engine, camera_width=args.camera_width, **options)
    config, recording_args = CONFIG, []
    if benchmark:
        from benchmark_manifest import experiment
        config = experiment(args, world.parent/'scene.json', CONFIG, ROOT, logs)
        recording = APP/'.runtime'/'collaboration'/('benchmark-'+logs.name)
        recording_args = ['--run-dir', str(recording)]
        print(f"Benchmark: {course} · {getattr(args, 'local_pose', 'wheel')} poses · {args.retrieval_mode} retrieval"
              f" · {'local only' if getattr(args, 'local_only', False) else 'collaborative'}\nRecording: {recording}", flush=True)
    children, files = [], []
    log_budget = ScopedLogBudget(logs)
    stopping = False
    route_ended = route_process = None
    route_code = None
    entity_worker = None
    scene_worker = None
    boundary_worker = None
    graph_worker = None
    entity_attempted = False

    def stop(signum, frame):
        nonlocal stopping
        stopping = True

    def start(name, command, environment):
        # O_APPEND is required for in-place bounded diagnostic tail retention.
        stream = (logs / f"{name}.log").open("ab")
        files.append(stream)
        process = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT,
                                   stdin=subprocess.DEVNULL, start_new_session=True)
        children.append((name, process))
        return process

    def check_children():
        nonlocal route_ended, route_code
        log_budget.tick()
        for name, process in children:
            code = process.poll()
            if name in ('entity_evaluation','scene_entity_evaluation','boundary_evaluation','scene_graph_evaluation'):
                continue  # Optional offline metric. A scorer failure cannot stop the live map.
            if name == 'route' and code is not None:
                if route_ended is None:
                    route_ended, route_code = time.monotonic(), code
                    print(f"Route exited ({code}). Rovers parked; see route.json and Simulation evaluation.", flush=True)
                continue
            if code is not None:
                raise RuntimeError(f"{name} exited ({process.returncode}); inspect {logs / (name + '.log')}")

    old = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        seed_args = ["--seed", str(args.noise_seed)] if benchmark else []
        start("gazebo", [gz, "sim", "--force-version", "8", "-s", "-r", "-v", "3", *seed_args, str(world)], native)
        bridges = {}
        for robot, domain in (("rover_a", 80), ("rover_b", 81)):
            bridges[robot] = start(robot, [python, str(HERE / "ros_bridge.py"), "--robot", robot, "--domain", str(domain),
                                          "--helper", str(helper), "--scene", str(world.parent / "scene.json"),
                                          "--sensor-profile", args.sensor_profile, "--noise-seed", str(args.noise_seed),
                                          "--ready-file", str(logs / f"{robot}.ready.json")], ros)
        deadline = time.monotonic() + 120
        print("Waiting for advancing RGB-D, laser scans, wheel odometry and simulation clock…", flush=True)
        while not stopping:
            check_children()
            if all(source_ready(logs / f"{robot}.ready.json", robot, domain, bridges[robot].pid)
                   for robot, domain in (("rover_a", 80), ("rover_b", 81))):
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"Cameras did not become ready within 120s. Check {logs}; try the other --render-engine.")
            time.sleep(.25)
        if not stopping and scan_pose:
            scan_nodes = {}
            for robot in bridges:
                scan_nodes[robot] = start('scan_' + robot, [python, str(HERE/'navigation.py'), '--slam-only',
                       '--robot', robot, '--log-dir', str(logs/('scan_'+robot)),
                       '--ready-file', str(logs/f'scan_{robot}.ready.json')], ros)
            deadline = time.monotonic() + 120.
            print('Waiting for independent laser maps and capture-time camera poses on both rovers…', flush=True)
            while not stopping:
                check_children()
                if all(navigation_ready(logs/f'scan_{robot}.ready.json', robot, domain, scan_nodes[robot].pid)
                       for robot, domain in (('rover_a', 80), ('rover_b', 81))):
                    break
                if time.monotonic() > deadline:
                    raise RuntimeError('Local laser SLAM did not become ready on both rovers; not starting the route.')
                time.sleep(.25)
        if not stopping:
            if not args.no_gui:
                start("gui", [gz, "sim", "--force-version", "8", "-g", "-v", "2"], native)
            if not args.sensors_only:
                truth_path = logs / 'truth.json'
                start('ground_truth', [python, str(HERE / 'ground_truth.py'), '--helper', str(helper),
                                       '--output', str(truth_path)], native)
                start("crossmaps", [python, str(APP / "crossmaps_collaborative.py"), "--config", str(config), *recording_args,
                                     '--simulation-truth', str(truth_path),
                                     '--simulation-scene', str(world.parent / 'scene.json')], ros)
            if benchmark:
                route_process = start('route', [python, str(HERE/'benchmark_route.py'), '--scene', str(world.parent/'scene.json'),
                                                '--execute'], ros)
            if args.nav2:
                navigation = {}
                for robot, domain in (("rover_a", 80), ("rover_b", 81)):
                    command = [python, str(HERE / 'navigation.py'), '--robot', robot,
                               '--ready-file', str(logs / f'navigation_{robot}.ready.json')]
                    if args.rviz not in (robot, 'both'):
                        command.append('--no-rviz')
                    navigation[robot] = start('navigation_' + robot, command, ros)
                print('Waiting for laser maps and active Nav2 stacks…', flush=True)
                navigation_deadline = time.monotonic() + 180.
                while not stopping:
                    check_children()
                    if all(navigation_ready(logs / f'navigation_{robot}.ready.json', robot, domain, navigation[robot].pid)
                           for robot, domain in (("rover_a", 80), ("rover_b", 81))):
                        print('Both Nav2 stacks ready. In RViz choose Nav2 Goal, click and drag a heading.', flush=True)
                        break
                    if time.monotonic() > navigation_deadline:
                        raise RuntimeError(f'Navigation did not become ready within 180s; inspect navigation logs in {logs}.')
                    time.sleep(.25)
            print("Sensors ready. " + ("CrossMaps: http://127.0.0.1:8767" if not args.sensors_only else "Sensors-only mode."), flush=True)
            print("Ctrl-C stops this simulation and its coordinator, not the real robots.\n"
                  + ("Scripted route owns the simulated rovers. Do not teleoperate." if benchmark else
                     "Drive: RViz Nav2 Goal; Cancel in Navigation 2 stops a goal." if args.nav2 else
                     "Drive: python simulation/gazebo/teleop.py --robot rover_a"), flush=True)
        started = time.monotonic()
        open_dashboard = getattr(args, 'open_dashboard', False) and not args.sensors_only
        while not stopping and (args.duration is None or time.monotonic() - started < args.duration):
            check_children()
            if (route_ended is not None and benchmark and course == 'maze' and not args.sensors_only
                    and not route_code and not entity_attempted and (logs/'probe-keyframe-truth.json').is_file()
                    and final_score(recording, logs.name, completed_only=True)):
                entity_attempted = True
                try:
                    entity_worker = start('entity_evaluation', [python, str(HERE/'probes/score_entities.py'), '--physical-terminal', '--part-shadow', '--part-link-shadow',
                        *(['--measured-part-replay'] if getattr(args,'measured_part_replay',False) else []),
                        str(logs), '--output', str(recording/'evidence/entity-evaluation.json')], native)
                    if getattr(args,'scene_entity_replay',False):
                        scene_worker=start('scene_entity_evaluation',[python,str(HERE/'probes/replay_scene_entities.py'),
                            str(logs),'--output',str(recording/'evidence/scene-entity-shadow.json')],native)
                    if (getattr(args,'boundary_evaluation',False) and not getattr(args,'local_only',False)
                            and getattr(args,'record_camera_ownership',None) is not False):
                        boundary_worker=start('boundary_evaluation',[python,str(HERE/'probes/evaluate_projective_evidence.py'),
                            str(logs),'--publish-dashboard'],dict(native,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'))
                    if not getattr(args,'local_only',False) and (logs/'probe-estimator-cutoff.json').is_file():
                        graph_worker=start('scene_graph_evaluation',[python,str(HERE/'probes/score_scene_graph.py'),
                            str(logs),'--write-sidecar'],dict(native,OPENBLAS_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1'))
                except OSError as exc:
                    print(f'Optional object evaluation unavailable: {exc}', file=sys.stderr, flush=True)
            if route_ended is not None and (route_code or args.exit_after_route):
                if final_score(recording, logs.name) or time.monotonic()-route_ended >= 12:
                    if ((entity_worker is None or entity_worker.poll() is not None or time.monotonic()-route_ended>(360 if getattr(args,'measured_part_replay',False) else 120)) and
                            (scene_worker is None or scene_worker.poll() is not None or time.monotonic()-route_ended>360) and
                            (boundary_worker is None or boundary_worker.poll() is not None or time.monotonic()-route_ended>120) and
                            (graph_worker is None or graph_worker.poll() is not None or time.monotonic()-route_ended>180)):
                        break
            if open_dashboard:
                try:
                    with socket.create_connection(('127.0.0.1', 8767), timeout=.2):
                        pass
                except OSError:
                    pass
                else:
                    open_dashboard = False
                    if sys.platform == 'darwin':
                        subprocess.run(['/usr/bin/open', 'http://127.0.0.1:8767'], check=False, timeout=8)
            time.sleep(.25)
    finally:
        print("Stopping owned simulation processes…", flush=True)
        try:
            try:
                if route_process is not None:
                    # Stop motion FIRST. Give the still-live scorer a chance
                    # to persist the terminal/cancelled window before teardown.
                    if route_process.poll() is None:
                        route_process.send_signal(signal.SIGINT)
                        try:
                            route_process.wait(timeout=2.)
                        except subprocess.TimeoutExpired:
                            pass
                    deadline = time.monotonic()+4.
                    while not final_score(recording, logs.name) and time.monotonic() < deadline:
                        time.sleep(.15)
                    if not final_score(recording, logs.name):
                        print('Final benchmark report unavailable; treat this trial as incomplete.', file=sys.stderr)
                        route_code = 1
                    elif args.exit_after_route:
                        status = json.loads((recording/'evidence/evaluation.json').read_text())['benchmark']['status']
                        route_code = int(status != 'completed' or bool(route_process.poll()))
            finally:
                stop_owned(children)
        finally:
            for stream in files:
                stream.close()
            for sig, handler in old.items():
                signal.signal(sig, handler)
    return int(bool(route_code))


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (RuntimeError, OSError, subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
        print(f"Simulation: {error}", file=sys.stderr)
        raise SystemExit(1)
    except KeyboardInterrupt:
        raise SystemExit(130)

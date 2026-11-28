"""Small per-trial provenance record. No sensor streams or environment secrets."""
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urlparse

MAZE_ID = 'rendezvous_maze_v1'
# XY is centered on EACH rover's local origin. The farthest maze wall corner is
# 18.65 m from either spawn, before odometry error. A wider address space leaves
# the sparse voxel pitch/occupancy cap and RGB-D/disk budgets unchanged.
MAZE_GRID_SIZE_M = 48.0
MAZE_MAX_SUBMAPS = 128


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def coordinator_config(args, base_config, *, scenario_id=None):
    """Read the pristine base profile and apply just this trial's treatments."""
    config = json.loads(Path(base_config).read_text())
    config['backend']['retrieval_mode'] = args.retrieval_mode
    if getattr(args, 'perspective_checks', False):
        config['backend']['perspective_checks'] = True
    if getattr(args, 'witness_search', False):
        config['backend']['witness_search'] = True
    pose_arm = getattr(args, 'local_pose', 'wheel')
    frame = {'wheel':'odom', 'scan':'map'}[pose_arm]
    for robot in config['robots']:
        robot['local_frame'] = frame
    local_only = getattr(args, 'local_only', False)
    config['backend']['shadow_mode'] = local_only
    if local_only:
        config['backend']['provisional_enabled'] = False
    maze = (scenario_id == MAZE_ID) if scenario_id is not None else getattr(args, 'course', None) == 'maze'
    if maze:
        config['perception']['parameters']['grid_size_m'] = MAZE_GRID_SIZE_M
        for robot in config['robots']:
            if robot.get('parameters', {}).get('grid_size_m', MAZE_GRID_SIZE_M) != MAZE_GRID_SIZE_M:
                raise ValueError('Per-rover grid_size_m conflicts with the fixed maze workspace')
        config['backend']['max_submaps'] = MAZE_MAX_SUBMAPS
    return config


def experiment(args, scene_path, base_config, root, logs):
    scene = json.loads(scene_path.read_text())
    route = scene['benchmark']
    config = coordinator_config(args, base_config, scenario_id=route['id'])
    pose_arm = getattr(args, 'local_pose', 'wheel')
    local_only = getattr(args, 'local_only', False)
    sim = Path(__file__).resolve().parent
    app = base_config.parent.parent
    # Include actual working-tree code, not just HEAD (experiments often precede a commit).
    sources = sorted({p for parent in (sim, app) for p in parent.glob('*.py') if not p.name.startswith('test_')}
                     | {sim/'gz_capture.cpp', sim/'rover_calibration.json', sim/'slam_params.yaml', base_config})
    code_hash = digest([(str(p.relative_to(root)), hashlib.sha256(p.read_bytes()).hexdigest()) for p in sources])
    try:
        head = subprocess.check_output(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                                       text=True, stderr=subprocess.DEVNULL, timeout=3).strip()
    except (OSError, subprocess.SubprocessError):
        head = 'unknown'
    # Same protocol_hash across appearance and retrieval arms; separate fields
    # identify the treatment. Sensor, route or calibration changes break pairing.
    route_keys = ('routes', 'phases', 'spawns', 'id', 'schema', 'zones')
    paired = {k: route[k] for k in route_keys if k in route}
    # Capture the actual scene physics/render geometry, not just its name.
    # A new trial has a new output path, so identify mesh URIs by bytes.
    world = ET.parse(scene_path.with_name('crossmaps_lab.sdf')).getroot()
    for visual in world.iter('visual'):
        for mat in visual.findall('material'):
            visual.remove(mat)
    mesh_digests = {}
    for uri in world.findall('.//mesh/uri'):
        path = Path(unquote(urlparse(uri.text).path))
        if path not in mesh_digests:
            mesh_digests[path] = hashlib.sha256(path.read_bytes()).hexdigest()
        uri.text = mesh_digests[path]
    paired['scene_geometry_hash'] = hashlib.sha256(ET.tostring(world)).hexdigest()
    paired.update(robots=scene['robots'], camera_width=args.camera_width, camera_hz=scene['camera_hz'],
                  sensor_profile=args.sensor_profile, noise_seed=args.noise_seed, render_engine=args.render_engine)
    workspace = {}
    if route['id'] == MAZE_ID:
        # The first pilot had 20 m / 64 submaps and censored the third hold.
        # Do not silently pair it with a bounded but differently sized run.
        workspace.update(grid_size_m=config['perception']['parameters']['grid_size_m'],
                         max_submaps=config['backend']['max_submaps'])
        # Explicit labels in addition to the SDF/phase digests: selecting the old
        # furniture alone does not mean the route or camera model is historical.
        workspace.update({key:route[key] for key in ('furnishings','route_variant') if key in route})
        paired['mapping_workspace'] = workspace
    settings = dict(appearance=route.get('appearance', args.appearance), retrieval_mode=args.retrieval_mode,
                    perspective_checks=config['backend'].get('perspective_checks', False),
                    witness_search=config['backend'].get('witness_search', False),
                    local_pose=pose_arm, alignment_mode='shadow' if local_only else 'automatic',
                    noise_seed=args.noise_seed, sensor_profile=args.sensor_profile,
                    camera_width=args.camera_width, protocol_hash=digest(paired),
                    code_hash=code_hash, git_head=head,
                    scene_geometry_hash=paired['scene_geometry_hash'], renderer=args.render_engine,
                    platform=platform.platform(), **workspace)
    route['experiment'] = settings
    scene_path.write_text(json.dumps(scene, indent=2)+'\n')
    path = logs/'coordinator-config.json'
    path.write_text(json.dumps(config, indent=2)+'\n')
    manifest = dict(schema=1, run_id=logs.name, scenario=route['id'], **settings,
                    architecture=platform.machine(),
                    coordinator_config_sha256=digest(config), camera_hz=scene['camera_hz'],
                    route_controller='scripted Gazebo feedback; not Nav2 performance')
    (logs/'experiment.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return path

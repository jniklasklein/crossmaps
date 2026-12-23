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
    config['backend']['entity_view_diversity'] = getattr(args, 'entity_view_diversity', False)
    if getattr(args,'encounter_local_constraints',False):
        config['backend']['encounter_local_constraints']=True
    if getattr(args,'material_contradiction_veto',False):
        config['backend']['material_contradiction_veto']=True
    if getattr(args,'encounter_strict_retry',False):
        if not config['backend'].get('encounter_local_constraints',False):
            raise ValueError('encounter_strict_retry requires encounter_local_constraints')
        config['backend']['encounter_strict_retry']=True
    if getattr(args, 'furnishing_identity', None) is not None:
        enabled=args.furnishing_identity
        config['backend']['object_rgbd_certificates']=enabled
        config['perception'].update(rgbd_detail_regions=10 if enabled else 0,source_mask_tracks=enabled)
    pose_arm = getattr(args, 'local_pose', 'wheel')
    frame = {'wheel':'odom', 'scan':'map'}[pose_arm]
    for robot in config['robots']:
        robot['local_frame'] = frame
    local_only = getattr(args, 'local_only', False)
    config['backend']['shadow_mode'] = local_only
    if local_only:
        config['backend']['provisional_enabled'] = False
    maze = (scenario_id == MAZE_ID) if scenario_id is not None else getattr(args, 'course', None) == 'maze'
    override = getattr(args, 'rendezvous_registration', None)
    config['backend']['rendezvous_registration'] = maze if override is None else override
    for group, key in [('perception','local_surface_boundaries'),('perception','record_camera_ownership'),('backend','structural_floor'),('backend','structural_walls'),
                       ('backend','compact_part_links'),('backend','scene_identity_repairs'),('backend','object_residual_guard')]:
        override = getattr(args, key, None)
        config[group][key] = maze if override is None else override
    held = getattr(args, 'registered_held_view', None)
    reacquire = getattr(args, 'compact_reacquisition', None)
    config['perception']['compact_reacquisition'] = maze if reacquire is None else reacquire
    if getattr(args,'contrast_witnesses',False) or getattr(args,'measured_part_recall',False):
        config['perception']['contrast_witnesses']=True
    if getattr(args,'measured_part_recall',False):
        config['perception']['measured_part_recall']=True
    if getattr(args,'arbitrate_local_parts',False):
        config['perception']['arbitrate_local_parts']=True
    if getattr(args,'local_object_recovery',False) or getattr(args,'arbitrate_local_parts',False):
        config['perception']['local_object_recovery']=True
    compute=getattr(args,'compute_path','stock')
    if compute not in ('stock','crops'):
        raise ValueError('Unknown experimental compute path')
    if compute!='stock':
        config['perception']['parameters']['clip_exact_crop_acceleration']=True
    config['backend']['registered_held_view'] = maze if held is None else held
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
                    local_surface_boundaries=config['perception']['local_surface_boundaries'],
                    record_camera_ownership=config['perception']['record_camera_ownership'],
                    compact_reacquisition=config['perception']['compact_reacquisition'],
                    contrast_witnesses=config['perception'].get('contrast_witnesses',False),
                    measured_part_recall=config['perception'].get('measured_part_recall',False),
                    local_object_recovery=config['perception'].get('local_object_recovery',False),
                    arbitrate_local_parts=config['perception'].get('arbitrate_local_parts',False),
                    encounter_local_constraints=config['backend'].get('encounter_local_constraints',False),
                    material_contradiction_veto=config['backend'].get('material_contradiction_veto',False),
                    encounter_strict_retry=config['backend'].get('encounter_strict_retry',False),
                    clip_exact_crop_acceleration=config['perception']['parameters'].get('clip_exact_crop_acceleration',False),
                    structural_floor=config['backend']['structural_floor'],
                    structural_walls=config['backend']['structural_walls'],
                    compact_part_links=config['backend']['compact_part_links'],
                    scene_identity_repairs=config['backend']['scene_identity_repairs'],
                    object_residual_guard=config['backend']['object_residual_guard'],
                    registered_held_view=config['backend']['registered_held_view'],
                    esam_detail_prompts=config['perception']['parameters'].get('esam_detail_prompts', 0),
                    perspective_checks=config['backend'].get('perspective_checks', False),
                    witness_search=config['backend'].get('witness_search', False),
                    rendezvous_registration=config['backend'].get('rendezvous_registration', False),
                    entity_view_diversity=config['backend']['entity_view_diversity'],
                    object_rgbd_certificates=config['backend'].get('object_rgbd_certificates',False),
                    rgbd_detail_regions=config['perception'].get('rgbd_detail_regions',0),
                    source_mask_tracks=config['perception'].get('source_mask_tracks',False),
                    local_pose=pose_arm, alignment_mode='shadow' if local_only else 'automatic',
                    noise_seed=args.noise_seed, sensor_profile=args.sensor_profile,
                    camera_width=args.camera_width, protocol_hash=digest(paired),
                    code_hash=code_hash, git_head=head,
                    scene_geometry_hash=paired['scene_geometry_hash'], renderer=args.render_engine,
                    platform=platform.platform(), **workspace)
    if pose_arm == 'scan':
        settings['laser_slam_profile'] = 'front-axle-pivot-v1'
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

"""Source-owned collaborative evidence, registration and reversible identity graph.

This module has no ROS, GPU, network or robot-control dependencies. An observation
is never fused into another robot's local map. The global map is a versioned view
of immutable keyframe evidence and independently optimized short submaps.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import hashlib
import io
import json
import math
import os
import stat
import time

import cv2
import numpy as np

from collab_geometry import (depth_points, geometry_descriptor, nearest, optimize_pose_graph,
                             pose_delta, transform, valid_transform, verify_rgbd, voxel_sample)
from collab_entity_recency import direct_entity_contradiction, recent_entity_support
from collab_material_evidence import contradiction as material_contradiction
from collab_object_certificates import object_certificates
from collab_identity_inspector import inspect_link, render_witness
from collab_membership import delayed_memberships, retained_surfaces
from collab_part_appearance import CAPTURE_DINO_VERSION, MAX_CAPTURE_DINO_SURFACES, descriptor as capture_descriptor, retained_support
from collab_provisional import derive_previews, quality_summary
from collab_retrieval import VerificationSchedule, pair_key
from collab_alignment_policy import AlignmentPolicy, RESEARCH_MODES
from collab_rendezvous_registration import RendezvousRegistration
import collab_camera_archive as camera_archive
from collab_revision import decide_revision
from collab_encounters import (certificate as encounter_certificate, corrected_seed as encounter_seed,
                               recovery_certificate as encounter_recovery)


# Display history, not graph constraints or an odometry product. Keep at most
# this many sources of path vertices per session (including the live endpoint).
TRAIL_POINTS = 384
TRAIL_STEP_M = .04
TRAIL_GAP_NS = 10_000_000_000


DEFAULTS = dict(shadow_mode=True, provisional_enabled=True, perspective_checks=False, witness_search=False, object_rgbd_certificates=False, structural_floor=False, compact_part_links=False, registered_held_view=False, rendezvous_registration=False, retrieval_mode='multicue', keyframe_seconds=8., keyframe_translation=.15,
                keyframe_rotation_deg=8., submap_translation=1., submap_rotation_deg=20.,
                submap_seconds=90., submap_keyframes=10, stationary_bootstrap_keyframes=6,
                max_keyframes=256, max_submaps=64, structural_walls=False, occluded_parent_shadow=False,
                scene_identity_repairs=False, object_residual_guard=False, encounter_local_constraints=False,
                encounter_strict_retry=False, material_contradiction_veto=False,
                max_store_bytes=2*1024**3, keyframe_points=2400, submap_points=5000,
                snapshot_points=16000, candidate_top_k=3, verifications_per_keyframe=2,
                min_visual_inliers=12, min_overlap=.25, max_registration_rmse=.065,
                corroboration_translation=.12, corroboration_rotation_deg=6.,
                transform_agreement_translation=.18, transform_agreement_rotation_deg=7.,
                entity_dino_similarity=.80, entity_clip_similarity=.50,
                entity_overlap=.25, entity_distance=.12, max_entities=256, entity_view_diversity=False)


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, deque)):
        return [plain(item) for item in value]
    return value


def unit(vector):
    if vector is None:
        return None
    vector = np.asarray(vector, dtype=np.float32).reshape(-1)
    norm = np.linalg.norm(vector)
    return vector/norm if len(vector) and np.isfinite(vector).all() and norm > 1e-7 else None


def cosine(a, b):
    a, b = unit(a), unit(b)
    return float(a @ b) if a is not None and b is not None and a.shape == b.shape else None


def identifier(*parts):
    # Hash canonical tuples: embedded slash characters can never alias identities.
    return hashlib.sha256(json.dumps(parts, separators=(',', ':')).encode()).hexdigest()[:20]


def reverified_incumbent(link_id, members, evidence, conflicts, previous_rgbd, protected, links, entities):
    """Keep an established pairing only if its current RGB-D proof tested every rival.

    Never displace manual decisions, other sensor-backed claims, or links to a
    third source. No grace period: if today's proof fails, yesterday's result
    grants no current membership.
    """
    if link_id not in previous_rgbd or not conflicts or protected.intersection(conflicts):
        return False
    weaker={tuple(r['members']):r for r in evidence.get('weaker_native_claims',())}
    prior_comparison=links[link_id].get('retained_over_native_claims',())
    sources={(entities[u]['robot_id'],entities[u]['session_id']) for u in members}
    for lid in conflicts:
        rival=links[lid]
        if (rival.get('operator_decision') or rival.get('confirmation_method')!='paired_geometry_and_appearance'
                or tuple(rival['members']) not in weaker or
                {(entities[u]['robot_id'],entities[u]['session_id']) for u in rival['members']}!=sources):
            return False
        # A previous *measured* competition may roll out of the five-capture
        # window. No passing pixel comparison now is not by itself a veto.
        # Continue only the SAME decision, with fresh independent RGB-D proof,
        # repeated tests on both sides and no new independent pooled claim.
        if weaker[tuple(rival['members'])]['best_score'] is None and (
                lid not in prior_comparison or rival.get('independently_corroborated')):
            return False
    return True


def entity_frame_window(frame_ids, distinct, diverse, limit=5):
    """A fixed capture budget per entity, newest first. No ground truth or shared IDs."""
    if not diverse:
        return list(frame_ids)[:limit]
    chosen, repeats = [], []
    for fid in frame_ids:
        if all(distinct(fid, older) for older in chosen):
            chosen.append(fid)
            if len(chosen) == limit:
                break
        elif len(repeats) < limit:
            repeats.append(fid)
    return (chosen + repeats)[:limit]


def revision_summary(pairs, history):
    order = ('withdrawn', 'challenged', 'switched', 'pinned', 'stable', 'waiting')
    focus = min(pairs, key=lambda p: order.index(p['status'])) if pairs else dict(status='waiting')
    return dict(focus, pairs=pairs, history=history)


def validate_config(config):
    unknown = set(config)-set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown collaborative backend options: {', '.join(sorted(unknown))}")
    values = dict(DEFAULTS, **config)
    if values['retrieval_mode'] not in ('multicue', 'geometry', *RESEARCH_MODES):
        raise ValueError('Unknown retrieval_mode')
    for key in ('shadow_mode', 'provisional_enabled', 'perspective_checks', 'witness_search', 'entity_view_diversity', 'object_rgbd_certificates', 'structural_floor', 'structural_walls', 'compact_part_links', 'registered_held_view', 'rendezvous_registration','occluded_parent_shadow','scene_identity_repairs','object_residual_guard','encounter_local_constraints','encounter_strict_retry','material_contradiction_veto'):
        if type(values[key]) is not bool:
            raise ValueError(f'{key} must be a JSON boolean')
    if values['encounter_strict_retry'] and not values['encounter_local_constraints']:
        raise ValueError('encounter_strict_retry requires encounter_local_constraints')
    integers = dict(submap_keyframes=(1, 64), stationary_bootstrap_keyframes=(1, 32),
                    max_keyframes=(1, 512), max_submaps=(1, 256),
                    max_store_bytes=(1024, 64*1024**3), keyframe_points=(12, 10000),
                    submap_points=(12, 20000), snapshot_points=(32, 100000), candidate_top_k=(1, 10),
                    verifications_per_keyframe=(0, 10), min_visual_inliers=(6, 200), max_entities=(1, 512))
    for key, (minimum, maximum) in integers.items():
        value = values[key]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f'{key} must be an integer in [{minimum}, {maximum}]')
    ranges = dict(keyframe_seconds=(0., 3600.), keyframe_translation=(0., 10.), keyframe_rotation_deg=(0., 180.),
                  submap_translation=(.05, 20.), submap_rotation_deg=(.1, 180.), submap_seconds=(.1, 3600.),
                  min_overlap=(.05, 1.), max_registration_rmse=(.005, .25), corroboration_translation=(.01, 5.),
                  corroboration_rotation_deg=(.1, 90.), transform_agreement_translation=(.01, 2.),
                  transform_agreement_rotation_deg=(.1, 45.), entity_dino_similarity=(0., 1.),
                  entity_clip_similarity=(-1., 1.), entity_overlap=(.05, 1.), entity_distance=(.01, .5))
    for key, (minimum, maximum) in ranges.items():
        value = values[key]
        if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError(f'{key} must be finite and in [{minimum}, {maximum}]')
    return values


class Backend:
    """Single-owner backend. Callers must serialize ingest/command/snapshot.

    Capacity limits stop *new retained evidence*, rather than silently deleting
    anchors or pretending an evicted trajectory is still reconstructible. Local
    preview/perception may continue; the dashboard exposes capacity_reached.
    """
    def __init__(self, config=None, store_dir=None, evidence_budget=None):
        self._overrides = dict(config or {})
        self.config = validate_config(config or {})
        self.store_dir = Path(store_dir).resolve() if store_dir else None
        # Optional run-wide disk/free-space admission guard. It must not mutate
        # the graph and is called with the exact prospective compressed size.
        self.evidence_budget = evidence_budget
        # Optional bounded, write-only decision timestamps. No scenario, phase
        # labels, expected answers, or simulator poses enter the matcher.
        self.match_events = None
        self.revision = 0
        self.sessions = {}
        self.robots = {}
        self.keyframes = {}
        self.submaps = {}
        self.constraints = {}
        self.candidates = {}
        self.verification_schedule = VerificationSchedule()
        self.alignment_policy = AlignmentPolicy()
        # One transient lead, not a graph edge. Losing it on restart is safe.
        self._deferred_witness = None
        self.entity_links = {}
        self.floor_patch_overlaps = []  # Diagnostic, recomputed; never an identity registry.
        self.entity_exclusions = set()
        self.entity_registry = {}
        self._occluded_shadows = {}
        self.entity_aliases = {}
        self._revision_pairs = {}
        self._revision_history = deque(maxlen=32)
        self._revision_view = None
        self.events = deque(maxlen=80)
        self.reference_session = None
        self.pending_anchors = []
        self.graph_status = {}
        self.store_bytes = 0
        self.capacity_reason = None
        self._entity_cache = []
        self.scene_local_equivalences = []
        self._scene_floor_cache = None
        self._scene_furnishing_cache = None
        self._preview_cache = ([], {})
        self._preview_key = None
        if self.store_dir:
            self.store_dir.mkdir(parents=True, exist_ok=True)
            self._restore()
            # A crash after a frame write but before the state checkpoint can
            # leave an unreferenced payload. Preserve it, but do not let it
            # disappear from the next run's byte-budget accounting.
            self.store_bytes = self._stored_payload_bytes()

    def _stored_payload_bytes(self):
        total = 0
        for path in self.store_dir.iterdir():
            name = path.name.removesuffix('.tmp')
            key = name[len('frame-'):-len('.npz')]
            if not (name.startswith('frame-') and name.endswith('.npz')
                    and len(key) == 20 and all(c in '0123456789abcdef' for c in key)):
                continue
            info = path.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise ValueError('Stored frame payload must be a regular, non-linked file')
            total += info.st_size
        return total

    def _event(self, kind, message, **details):
        self.events.append(dict(time=time.time(), kind=kind, message=message, **plain(details)))

    def _session(self, robot, session):
        return identifier('source', robot, session)

    def mark_trajectory_gap(self, robot_id, session_id):
        """Called under the backend lock when pose validation/TF drops.

        Keep the last accepted marker; do not create a session or a pose from a
        preview. A transition changes revision once, not on every rejected image.
        """
        source = self.sessions.get(self._session(robot_id, session_id))
        trail = source.get('trail') if source else None
        if not trail or not trail['latest'] or trail['tracking_lost']:
            return False
        trail['tracking_lost'] = True
        self.revision += 1
        return True

    def _record_trajectory_pose(self, source, obs, anchor, *, disconnected=False):
        """Keep accepted body poses relative to measured *keyframes*, not world.

        An internal keyframe can move relative to its own submap during a graph
        solve. Store the offset to that keyframe even for non-keyframe updates.
        """
        trail = source.setdefault('trail', dict(points=[], latest=None, tracking_lost=False))
        mount = obs.get('T_camera_base')
        frame = 'camera_optical' if mount is None else 'base'
        local_pose = obs['T_local_camera'] if mount is None else obs['T_local_camera'] @ mount
        relative = np.linalg.inv(anchor['T_local_camera']) @ local_pose
        last = trail['latest']
        split = (disconnected or trail['tracking_lost'] or last is None or frame != last['frame']
                 or obs['stamp_ns'] - last['stamp_ns'] > TRAIL_GAP_NS)
        points = trail['points']
        # Do not consume the path budget idling in place. Latest heading/position
        # still updates on *every* accepted observation, including a turn in place.
        store = split or not points
        if not store:
            previous = points[-1]
            other = self.keyframes[previous['anchor']]
            old_p = other['T_local_camera'][:3, :3] @ previous['p'] + other['T_local_camera'][:3, 3]
            store = (other['submap_id'] != anchor['submap_id'] or
                     np.linalg.norm(local_pose[:3, 3] - old_p) >= TRAIL_STEP_M)
        if store:
            points.append(dict(anchor=anchor['id'], seq=obs['seq'], p=relative[:3, 3].tolist(),
                               split=split, frame=frame))
            if len(points) >= TRAIL_POINTS:  # reserve one transient live endpoint
                del points[:len(points) - TRAIL_POINTS + 1]
        trail.update(latest=dict(anchor=anchor['id'], seq=obs['seq'], stamp_ns=obs['stamp_ns'],
                                 relative=relative.tolist(), frame=frame), tracking_lost=False)

    def _trajectory_snapshot(self, source):
        trail = source.get('trail')
        if not trail or not trail['latest']:
            return dict(latest=None, segments=[], tracking_lost=False)
        latest = trail['latest']
        owner = self.keyframes[latest['anchor']]
        measured = owner['T_submap_camera'] @ latest['relative']
        tip = dict(submap_id=owner['submap_id'], seq=latest['seq'], stamp_ns=latest['stamp_ns'],
                   frame=latest['frame'], T_submap_pose=measured)
        points = trail['points']
        if not points or points[-1]['seq'] != latest['seq']:
            points = [*points, dict(anchor=latest['anchor'], p=np.asarray(latest['relative'])[:3, 3],
                                    frame=latest['frame'], split=False)]
        segments = []
        for vertex in points:
            anchor = self.keyframes[vertex['anchor']]
            T, sid = anchor['T_submap_camera'], anchor['submap_id']
            p = np.round(T[:3, :3] @ vertex['p'] + T[:3, 3], 4).tolist()
            if not segments or vertex['split'] or sid != segments[-1]['submap_id']:
                segments.append(dict(submap_id=sid, frame=vertex['frame'],
                                     break_before=not segments or vertex['split'], points=[]))
            if not segments[-1]['points'] or p != segments[-1]['points'][-1]:
                segments[-1]['points'].append(p)
        return dict(latest=tip, segments=segments, tracking_lost=trail['tracking_lost'])

    def _cache_features(self, frame):
        matrix = {}
        reliable = sorted((surface for surface in frame['surfaces'] if surface['quality'] >= .3
                           and not str(surface.get('entity_id')).startswith(('mask:', 'floor:', 'wall:'))), key=lambda surface: -surface['quality'])[:32]
        for name in ('dino', 'clip'):
            vectors = [surface[name] for surface in reliable if surface[name] is not None]
            matrix[name] = np.vstack(vectors) if vectors and all(vector.shape == vectors[0].shape for vector in vectors) else None
        frame['_surface_features'] = matrix
        gray = cv2.resize(cv2.cvtColor(frame['rgb'], cv2.COLOR_BGR2GRAY), (64, 48)).astype(np.float32)
        frame['_view_thumbnail'] = (gray-float(gray.mean()))/max(10., float(gray.std()))
        depth = cv2.resize(frame['depth'], (64, 48), interpolation=cv2.INTER_NEAREST)
        frame['_depth_thumbnail'] = depth
        # Low-pass before focus scoring prevents single-pixel sensor noise from
        # masquerading as recovered scene detail. Contrast normalization makes
        # exposure-only differences uninteresting.
        gray = cv2.resize(cv2.cvtColor(frame['rgb'], cv2.COLOR_BGR2GRAY), (320, 240)).astype(np.float32)
        gray = cv2.GaussianBlur(gray, (3, 3), .8)
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        tiles = [float(np.var(lap[y:y+60, x:x+80])) / max(100., float(np.var(gray[y:y+60, x:x+80])))
                 for y in range(0, 240, 60) for x in range(0, 320, 80)]
        focus = float(np.median(tiles))
        frame['_retention_quality'] = dict(
            depth_coverage=float(np.mean(np.isfinite(frame['depth']) & (frame['depth'] > 0))),
            focus=focus, focus_level=int(np.clip(math.floor(math.log2(max(.02, focus)/.02)), 0, 8)),
            focus_tiles=tiles)

    @staticmethod
    def _quality_improvement(obs, nearby):
        if not nearby:
            return None
        quality = obs['_retention_quality']
        previous = [frame['_retention_quality'] for frame in nearby]
        best_coverage = max(item['depth_coverage'] for item in previous)
        if quality['depth_coverage'] >= best_coverage + .05 - 1e-9:
            return 'depth_coverage_improved'
        # Equal overall coverage may still expose previously unmeasured parts
        # of the scene. Compare with the union, so alternating dropout masks
        # cannot endlessly manufacture "new" support.
        depth = obs['_depth_thumbnail']
        valid = np.isfinite(depth) & (depth > 0)
        previously_measured = np.logical_or.reduce([
            np.isfinite(frame['_depth_thumbnail']) & (frame['_depth_thumbnail'] > 0) for frame in nearby])
        if float(np.mean(valid & ~previously_measured)) >= .05:
            return 'depth_support_improved'
        best_focus = max(item['focus'] for item in previous)
        best_tiles = np.max([item['focus_tiles'] for item in previous], axis=0)
        current_tiles = np.asarray(quality['focus_tiles'])
        better_tiles = (current_tiles >= 1.75*best_tiles) & (current_tiles >= best_tiles + .02)
        if (quality['depth_coverage'] >= best_coverage - .02
                and quality['focus_level'] > max(item['focus_level'] for item in previous)
                and quality['focus'] >= max(best_focus*1.75, best_focus+.02)
                and float(np.mean(better_tiles)) >= .5):
            return 'image_detail_improved'
        return None

    @staticmethod
    def _same_retention_view(first, second):
        """Ignore exposure/noise; retain broad appearance or measured-depth change.

        This is an admission heuristic, never a geometric verification or an
        independent-view vote. Small moving objects must not fill the store.
        """
        image_delta = np.abs(first['_view_thumbnail'] - second['_view_thumbnail'])
        image_changed = float(image_delta.mean()) >= .20 and float(np.mean(image_delta >= .30)) >= .20
        a, b = first['_depth_thumbnail'], second['_depth_thumbnail']
        valid_a, valid_b = np.isfinite(a) & (a > 0), np.isfinite(b) & (b > 0)
        common = valid_a & valid_b
        # Missing measurements alone are not new geometry.
        changed = common & (np.abs(a-b) >= np.maximum(.08, .04*np.minimum(a, b)))
        depth_changed = int(common.sum()) >= 48 and float(changed.mean()) >= .15
        return not (image_changed or depth_changed)

    def _retention_decision(self, source, obs, last):
        if last is None:
            return True, 'first_capture'
        same_space = all(last[key] == obs[key] for key in ('calibration_id', 'feature_space_id'))
        if not same_space:
            return True, 'calibration_or_feature_space_changed'
        distance, angle = pose_delta(last['T_local_camera'], obs['T_local_camera'])
        if distance >= self.config['keyframe_translation'] or angle >= math.radians(self.config['keyframe_rotation_deg']):
            return True, 'viewpoint_changed'
        nearby = []
        for key in source['keyframe_ids']:
            frame = self.keyframes[key]
            if any(frame[name] != obs[name] for name in ('calibration_id', 'feature_space_id')):
                continue
            distance, angle = pose_delta(frame['T_local_camera'], obs['T_local_camera'])
            if distance < self.config['keyframe_translation'] and angle < math.radians(self.config['keyframe_rotation_deg']):
                nearby.append(frame)
        improvement = self._quality_improvement(obs, nearby)
        if improvement:
            return True, improvement
        elapsed = (obs['stamp_ns']-last['stamp_ns'])/1e9
        if elapsed < self.config['keyframe_seconds']:
            return False, 'capture_interval'
        if len(nearby) < self.config['stationary_bootstrap_keyframes']:
            return True, 'stationary_bootstrap'
        if any(self._same_retention_view(frame, obs) for frame in nearby):
            return False, 'redundant_view'
        return True, 'rgbd_changed'

    def _evidence_outcome(self, source, outcome, reason, **details):
        evidence = source.setdefault('evidence', dict(counts={}))
        counts = evidence.setdefault('counts', {})
        counts[outcome] = counts.get(outcome, 0) + 1
        evidence.update(outcome=outcome, reason=reason, seq=source['last_seq'],
                        stamp_ns=source['last_stamp_ns'], **details)

    def _capacity_reached(self, source, reason, code):
        self.capacity_reason = reason
        source['status'] = 'capacity_reached'
        self._evidence_outcome(source, 'capacity_reached', code)
        self.mark_trajectory_gap(source['robot_id'], source['session_id'])
        self.revision += 1
        return self.snapshot()

    def _distinct_views(self, a, b):
        distance, angle = pose_delta(a['T_local_camera'], b['T_local_camera'])
        moved = distance >= self.config['corroboration_translation'] or angle >= math.radians(self.config['corroboration_rotation_deg'])
        # External odometry alone is not evidence of an independent view: it can
        # drift while the camera image remains unchanged. Brightness-normalize.
        changed = float(np.mean(np.abs(a['_view_thumbnail']-b['_view_thumbnail']))) >= .12
        return moved and changed

    def identity_inspection(self, link_id):
        """Lazy explanation of a stored identity proposal, not a new decision."""
        return inspect_link(self, link_id, identifier)

    def identity_evidence_image(self, link_id, member_id, frame_id):
        """JPEG of measured camera-space support for this link's witness only."""
        return render_witness(self, link_id, member_id, frame_id, identifier)

    def _validated(self, observation):
        result = dict(observation)
        for key in ('robot_id', 'session_id', 'seq', 'stamp_ns', 'T_local_camera', 'K', 'rgb', 'depth'):
            if key not in result:
                raise ValueError(f"Observation missing {key}")
        result['robot_id'], result['session_id'] = str(result['robot_id']), str(result['session_id'])
        if not result['robot_id'] or not result['session_id']:
            raise ValueError('Robot and session IDs must not be empty')
        result['seq'], result['stamp_ns'] = int(result['seq']), int(result['stamp_ns'])
        result['T_local_camera'] = valid_transform(result['T_local_camera'])
        if result.get('T_camera_base') is not None:
            # Optional display metadata cannot invalidate otherwise sound mapping
            # evidence. A malformed mount falls back to the labelled optical pose.
            try:
                result['T_camera_base'] = valid_transform(result['T_camera_base'])
            except (TypeError, ValueError, OverflowError):
                result['T_camera_base'] = None
        result['K'] = np.asarray(result['K'], dtype=float)
        result['rgb'] = np.asarray(result['rgb'], dtype=np.uint8)
        result['depth'] = np.asarray(result['depth'], dtype=np.float32)
        if result['K'].shape != (3, 3) or not np.isfinite(result['K']).all() or min(result['K'][0, 0], result['K'][1, 1]) <= 0:
            raise ValueError('Invalid camera intrinsic matrix')
        if result['rgb'].ndim != 3 or result['rgb'].shape[2] != 3 or result['depth'].shape != result['rgb'].shape[:2]:
            raise ValueError('Registered RGB/depth dimensions differ')
        result['feature_space_id'] = str(result.get('feature_space_id', 'unknown'))
        result['calibration_id'] = str(result.get('calibration_id', 'unknown'))
        result['global_descriptor'] = unit(result.get('global_descriptor'))
        points, colors = result.get('points_camera'), result.get('colors')
        if points is None:
            points, colors = depth_points(result['depth'], result['K'], result['rgb'])
        points = np.asarray(points, dtype=np.float32).reshape(-1, 3)
        if colors is None or np.asarray(colors).shape != points.shape:
            colors = np.full(points.shape, 170, dtype=np.uint8)
        result['points_camera'], result['colors'] = voxel_sample(points, np.asarray(colors, dtype=np.uint8), limit=self.config['keyframe_points'])
        result['geometry_descriptor'] = geometry_descriptor(result['points_camera'])
        surfaces = []
        if result.get('capture_dino_version') != CAPTURE_DINO_VERSION:
            result.pop('capture_dino_version',None)
        have_capture_encoding='capture_dino_version' in result
        capture_count=0
        for item in retained_surfaces(result.get('surfaces', [])):
            if self.config['compact_part_links'] and str(item.get('entity_id')).startswith('mask:part:'):
                from collab_compact_parts import compact_support
                support=compact_support(item.get('points_camera', []))
            else:
                support = retained_support(item.get('points_camera', []))
            if len(support) < 3:
                continue
            surfaces.append(dict(local_id=str(item['local_id']), entity_id=None if item.get('entity_id') is None else str(item['entity_id']),
                                 points_camera=support, dino=unit(item.get('dino')), clip=unit(item.get('clip')),
                                 quality=float(np.clip(item.get('quality', 0.), 0, 1))))
            if (self.config['occluded_parent_shadow'] and str(item.get('entity_id')).startswith('mask:part:')
                    and item.get('observation_support')=='current_mask_depth'):
                surfaces[-1]['observation_support']='current_mask_depth'
            if have_capture_encoding and capture_count<MAX_CAPTURE_DINO_SURFACES:
                cap=capture_descriptor(item.get('capture_dino'))
                if cap is not None:
                    surfaces[-1]['capture_dino']=cap
                    capture_count+=1
        result['surfaces'] = surfaces
        # Pair votes are scoped to measured segments from this capture only.
        # Older recordings have no such evidence; missing is not a negative.
        raw_pairs = result.get('part_mask_pairs')
        if raw_pairs is not None:
            retained = {s['local_id'] for s in surfaces}
            votes = {}
            for row in raw_pairs[:64]:
                ids = row.get('local_ids') if isinstance(row, dict) else None
                if not isinstance(ids, (list, tuple)) or len(ids) != 2 or not all(isinstance(s,str) and s in retained for s in ids) or ids[0] == ids[1]:
                    continue
                key = tuple(sorted(ids))
                joint, separate = row.get('joint') is True, row.get('separate') is True
                if joint or separate:
                    prev = votes.get(key, (False, False))
                    votes[key] = (prev[0] or joint, prev[1] or separate)
            result['part_mask_pairs'] = [dict(local_ids=list(k), joint=v[0], separate=v[1]) for k,v in sorted(votes.items())]
        self._cache_features(result)
        return result

    def ingest(self, observation):
        obs = self._validated(observation)
        capture=obs.pop('_capture_camera_ownership',None)
        # Only the calibrated in-process capture may attach optional camera
        # evidence. Never ingest a pre-encoded ownership claim over a transport.
        obs.pop(camera_archive.FIELD,None);obs.pop(camera_archive.STATUS,None)
        robot, session = obs['robot_id'], obs['session_id']
        source_id = self._session(robot, session)
        source = self.sessions.get(source_id)
        if source is None:
            source = self.sessions[source_id] = dict(id=source_id, robot_id=robot, session_id=session, frames=0,
                last_seq=-1, last_stamp_ns=-1, keyframe_ids=[], submap_ids=[], status='observing', rejected_poses=0)
            previous = self.robots.get(robot)
            self.robots[robot] = source_id
            if previous:
                # Even if the first new-session input is pose-rejected and no
                # graph solve happens, do not display the old source's swatch.
                self.floor_patch_overlaps = [r for r in self.floor_patch_overlaps if robot not in r['robot_ids']]
            if previous:self._occluded_shadows.pop(previous,None)
            if previous:
                self._revision_pairs = {k: d for k, d in self._revision_pairs.items()
                                        if previous not in d['sessions']}
            # Decisions about an old odometry origin cannot govern a new session.
            if previous:
                self._revision_pairs = {k: v for k, v in self._revision_pairs.items()
                                        if previous not in v['sessions']}
            self._event('session', f'{robot}: new source session; local IDs are not inherited', previous_session=previous, source=source_id)
            if self.reference_session is None:
                self.reference_session = source_id
        if obs['seq'] <= source['last_seq'] or obs['stamp_ns'] <= source['last_stamp_ns']:
            return self.snapshot()  # duplicate / reordered evidence must not vote twice
        source.update(last_seq=obs['seq'], last_stamp_ns=obs['stamp_ns'], frames=source['frames']+1,
                      last_received=time.time(), pose_quality=plain(obs.get('pose_quality', 'external_tf_not_validated')))
        if not obs.get('integration_allowed', True):
            first_diagnostic = (source['status'] != 'pose_inconsistent'
                                and isinstance(source['pose_quality'], dict)
                                and 'capture_chain' in source['pose_quality'])
            if first_diagnostic:
                # The rolling events and last pose are quickly overwritten by
                # generic "revalidation required". Keep ONE onset per session,
                # even if neither rover later manages to retain another frame.
                source['last_rejection_onset'] = dict(stamp_ns=obs['stamp_ns'], seq=obs['seq'],
                                                      pose_quality=source['pose_quality'])
            source['status'] = 'pose_inconsistent'
            source['rejected_poses'] += 1
            self._evidence_outcome(source, 'pose_rejected', 'pose_check')
            self.mark_trajectory_gap(robot, session)
            self._event('pose_rejected', f'{robot}: observation excluded from mapping', pose_quality=source['pose_quality'])
            self.revision += 1
            if first_diagnostic:
                self._persist_state()
            return self.snapshot()
        source['status'] = 'observing'
        last = self.keyframes.get(source['keyframe_ids'][-1]) if source['keyframe_ids'] else None
        retain, retention_reason = self._retention_decision(source, obs, last)
        if not retain:
            self._record_trajectory_pose(source, obs, last)
            self._evidence_outcome(source, 'redundant' if retention_reason == 'redundant_view' else 'interval_skipped', retention_reason)
            self.revision += 1
            return self.snapshot()
        if len(self.keyframes) >= self.config['max_keyframes']:
            return self._capacity_reached(source, 'Retained keyframe capacity reached; existing evidence preserved.', 'max_keyframes')
        submap = self.submaps.get(source['submap_ids'][-1]) if source['submap_ids'] else None
        new_submap = submap is None
        if submap:
            distance, angle = pose_delta(submap['T_local_submap'], obs['T_local_camera'])
            age = (obs['stamp_ns']-submap['start_stamp_ns'])/1e9
            new_submap = (distance >= self.config['submap_translation'] or angle >= math.radians(self.config['submap_rotation_deg'])
                          or age >= self.config['submap_seconds'] or len(submap['keyframe_ids']) >= self.config['submap_keyframes']
                          or submap['calibration_id'] != obs['calibration_id']
                          or (last is not None and last['feature_space_id'] != obs['feature_space_id']))
        if new_submap:
            if len(self.submaps) >= self.config['max_submaps']:
                return self._capacity_reached(source, 'Submap limit reached; existing graph preserved.', 'max_submaps')
        # Prepare the exact payload before changing any graph/evidence state.
        # A too-large frame must never sneak past the byte limit by one frame.
        submap_id = (identifier('submap', robot, session, len(source['submap_ids']))
                     if new_submap else submap['id'])
        obs['id'] = identifier('keyframe', robot, session, obs['seq'])
        obs['source_id'], obs['submap_id'] = source_id, submap_id
        if capture is not None and self.store_dir is not None:
            packet,status=camera_archive.encode(obs,capture)
            obs[camera_archive.STATUS]=status
            if packet is not None:obs[camera_archive.FIELD]=packet
        def admit(n):
            if self.store_bytes+n>self.config['max_store_bytes']:
                return False,'Retained evidence byte limit would be exceeded; existing evidence preserved.','max_store_bytes'
            if self.evidence_budget is not None:
                allow,reason=self.evidence_budget(n)
                if not allow:return False,str(reason),'external_storage_budget'
            return True,None,None
        payload=self._encode_frame(obs);allowed,reason,code=admit(len(payload))
        if not allowed and camera_archive.STATUS in obs:
            # A display supplement may use spare space, never take the last
            # admissible graph keyframe away. Re-check the exact reduced NPZ.
            obs.pop(camera_archive.FIELD,None);obs.pop(camera_archive.STATUS,None)
            payload=self._encode_frame(obs);allowed,reason,code=admit(len(payload))
        if not allowed:return self._capacity_reached(source,reason,code)
        # Write before publishing the corresponding graph mutation. I/O failures
        # leave the in-memory graph unchanged (a recoverable orphan frame is safer
        # than a checkpoint referencing an unwritten frame).
        self._persist_frame(obs, payload)
        self.store_bytes += len(payload)
        if new_submap:
            previous = submap
            submap = dict(id=submap_id, source_id=source_id, robot_id=robot, session_id=session,
                          start_stamp_ns=obs['stamp_ns'], calibration_id=obs['calibration_id'], keyframe_ids=[],
                          T_local_submap=obs['T_local_camera'].copy(), T_world_submap=obs['T_local_camera'].copy(),
                          aligned=source_id == self.reference_session, points=np.empty((0, 3)), colors=np.empty((0, 3), dtype=np.uint8))
            if previous:
                submap['T_world_submap'] = previous['T_world_submap'] @ np.linalg.inv(previous['T_local_submap']) @ submap['T_local_submap']
                submap['aligned'] = previous['aligned']
                edge_id = identifier('odometry', previous['id'], submap_id)
                endpoint_quality = (self.keyframes[previous['keyframe_ids'][0]].get('pose_quality'), obs.get('pose_quality'))
                has_recovery = any(isinstance(q, dict) and q.get('mapping_pose_corrected') for q in endpoint_quality)
                self.constraints[edge_id] = dict(id=edge_id, source=submap_id, target=previous['id'],
                    T_target_source=np.linalg.inv(previous['T_local_submap']) @ submap['T_local_submap'],
                    kind='odometry', state='accepted', active=True, translation_sigma=.10, rotation_sigma=math.radians(8),
                    provenance='local_pose_with_rgbd_recovery' if has_recovery else 'external_odometry_not_validated',
                    corroborations=0)
            self.submaps[submap_id] = submap
            source['submap_ids'].append(submap_id)
        obs['T_submap_camera'] = np.linalg.inv(submap['T_local_submap']) @ obs['T_local_camera']
        self.keyframes[obs['id']] = obs
        source['keyframe_ids'].append(obs['id'])
        submap['keyframe_ids'].append(obs['id'])
        self._observe_occlusion_shadow(obs)
        self._evidence_outcome(source, 'retained', retention_reason,
                               last_retained_stamp_ns=obs['stamp_ns'],
                               last_retained_received_monotonic=obs.get('received_monotonic'),
                               last_retained_unix=time.time())
        self._record_trajectory_pose(source, obs, obs)
        self._rebuild_submap(submap)
        self._retrieve(obs)
        self._apply_pending_anchors()
        self._optimize()
        self._update_entities()
        if self.match_events is not None:
            self.match_events.mark_capture_owners(obs['id'],self._entity_cache)
            self.match_events.mark_capture_contests(obs['id'],self.entity_links)
            from collab_shared_ids import effective_shared_roster
            current = {r:self.sessions[src]['session_id'] for r,src in self.robots.items()}
            self.match_events.mark_capture_scene_owners(obs['id'], effective_shared_roster(self.scene_inputs(), current))
        self.revision += 1
        self._persist_state()
        return self.snapshot()

    def _observe_occlusion_shadow(self,frame):
        if not self.config['occluded_parent_shadow']:return
        src=frame['source_id']
        if self.robots.get(frame['robot_id'])!=src:return
        from collab_occluded_parts import SourceOcclusionParents
        if src not in self._occluded_shadows:self._occluded_shadows[src]=SourceOcclusionParents(src)
        self._occluded_shadows[src].observe(frame,lambda a,b:self._distinct_views(self.keyframes[a],self.keyframes[b]))

    def _rebuild_submap(self, submap):
        points, colors = [], []
        for key in submap['keyframe_ids']:
            frame = self.keyframes[key]
            points.append(transform(frame['points_camera'], frame.get('T_submap_camera', np.linalg.inv(submap['T_local_submap']) @ frame['T_local_camera'])))
            colors.append(frame['colors'])
        if points:
            submap['points'], submap['colors'] = voxel_sample(np.vstack(points), np.vstack(colors), size=.055, limit=self.config['submap_points'])

    def _scores(self, first, second):
        scores = {}
        a, b = first.get('geometry_descriptor'), second.get('geometry_descriptor')
        if a is not None and b is not None:
            scores['geometry'] = float(np.exp(-np.linalg.norm(a-b)/max(.3, np.linalg.norm(a)+np.linalg.norm(b))))
        # Candidate-stage ablation only: point-cloud shape is the sole descriptor.
        # The verification budget, exploration scheduler and RGB-D verifier stay fixed.
        if self.config['retrieval_mode'] == 'geometry':
            return scores
        appearance = cosine(first.get('global_descriptor'), second.get('global_descriptor'))
        if appearance is not None:
            scores['appearance'] = max(0., appearance)
        for field in ('dino', 'clip'):
            a, b = first['_surface_features'][field], second['_surface_features'][field]
            if a is not None and b is not None and a.shape[1] == b.shape[1]:
                similarities = (a @ b.T).reshape(-1)
                count = min(3, len(similarities))
                scores[field] = float(np.partition(similarities, -count)[-count:].mean())
        return scores

    def _witness_nomination(self, observation, pool):
        """Spend at most one retrieval slot looking for *new* support of a
        measured, unconfirmed edge. A predicted pose is never passed to verification."""
        from collab_witness_search import rank_witnesses
        source = observation['source_id']
        # Don't use withdrawn hypotheses, manually decided pairs, or keep
        # probing for a first confirmation when this pair is already aligned.
        retired = set()
        usable = []
        for edge in reversed(self.constraints.values()):
            if edge['kind'] != 'loop':
                continue
            s, t = edge.get('source_session'), edge.get('target_session')
            if source not in (s, t):
                continue
            other = t if s == source else s
            if edge.get('active') or edge.get('operator_decision'):
                retired.add(other)
            if (edge.get('state') == 'verified' and not edge.get('operator_decision')
                    and other in self.robots.values() and not self._revision_pairs.get(
                        self._revision_key((source, other)), {}).get('hold')):
                usable.append((edge, other, s == source))
        retired.update(other for other in {item[1] for item in usable} - retired
                       if self._revision_pin((source, other)))
        usable = [item for item in usable if item[1] not in retired][:8]
        if not usable:
            return None
        edge, other, forward = usable[(self.verification_schedule.turn // 3) % len(usable)]
        old_q, old_t = (self.keyframes[edge[k]] for k in ('source_frame','target_frame'))
        transform = edge['T_targetlocal_sourcelocal']
        if not forward:
            old_q, old_t, transform = old_t, old_q, np.linalg.inv(transform)
        changed = self._distinct_views(old_q, observation)
        eligible = [frame for frame, _ in pool if frame['source_id'] == other
                    and (changed or self._distinct_views(old_t, frame))]
        for target, _ in rank_witnesses(observation, eligible, transform, target_source_id=other):
            scores = self._scores(observation, target)
            if scores:
                candidate = self._proposal(observation, target, scores, 'predicted_overlap_for_independent_check')
                candidate['witness_seed_id'] = edge['id']
                return candidate
        return None

    def _consume_deferred_witness(self):
        c, self._deferred_witness = self._deferred_witness, None
        if c is None or pair_key(c['source'], c['target']) in self.verification_schedule.checked:
            return None
        seed = self.constraints.get(c.get('witness_seed_id'))
        if not seed or seed.get('kind') != 'loop' or seed['state'] != 'verified' or seed.get('operator_decision'):
            return None
        a,b = (self.keyframes.get(c[k]) for k in ('source','target'))
        if (not a or not b or a['robot_id'] == b['robot_id'] or a['feature_space_id'] != b['feature_space_id']
                or any(self.robots.get(f['robot_id']) != f['source_id'] for f in (a,b))):
            return None
        pair = {a['source_id'], b['source_id']}
        if (pair != {seed['source_session'], seed['target_session']}
                or self._revision_pairs.get(self._revision_key(pair), {}).get('hold')
                or self._revision_pin(sorted(pair))
                or any(e.get('kind') == 'loop' and {e.get('source_session'),e.get('target_session')} == pair
                       and (e.get('active') or e.get('operator_decision')) for e in self.constraints.values())):
            return None
        return c

    def _retrieve(self, observation):
        schedule = self.verification_schedule
        current = set(self.robots.values())
        if observation['source_id'] not in current:
            return
        mode = self.config['retrieval_mode']
        if mode in RESEARCH_MODES:
            budget = self.config['verifications_per_keyframe']
            ranked, jobs = self.alignment_policy.nominate(self, observation, mode, budget)
            targets = dict(jobs)
            targets.update(ranked[:self.config['candidate_top_k']])
            for fid, score in targets.items():
                candidate = self._proposal(observation, self.keyframes[fid], {mode:score}, mode)
                self.candidates[candidate['id']] = candidate
                if (fid, score) in jobs:
                    self._check_candidate(candidate, mode)
            while len(self.candidates) > 300:
                self.candidates.pop(next(iter(self.candidates)))
            return
        pool = []
        for target in self.keyframes.values():
            if (target['robot_id'] == observation['robot_id'] or target['source_id'] not in current
                    or target['feature_space_id'] != observation['feature_space_id']
                    or pair_key(target['id'], observation['id']) in schedule.checked):
                continue
            scores = self._scores(observation, target)
            if scores:
                pool.append((target, scores))
        selected = {}
        for cue in ('appearance', 'geometry', 'dino', 'clip'):
            ranked = sorted((item for item in pool if cue in item[1]), key=lambda item: (-item[1][cue], item[0]['id']))
            for target, scores in ranked[:self.config['candidate_top_k']]:
                selected[target['id']] = (target, scores)
        priority = lambda item: (-schedule.live_priority(observation, *item), item[0]['id'])
        diversified = sorted(pool, key=priority)
        for target, cues in diversified[:self.config['candidate_top_k']]:
            selected[target['id']] = (target, cues)
        # Also nominate one plausible frame from under-checked submaps outside
        # the top per-cue lists. Re-ranking a collapsed shortlist is not enough.
        cells = set()
        for target, cues in sorted(diversified, key=lambda item: schedule.cell_checks[
                pair_key(observation['submap_id'], item[0]['submap_id'])]):
            if target['submap_id'] not in cells:
                selected[target['id']] = (target, cues)
                cells.add(target['submap_id'])
                if len(cells) >= self.config['candidate_top_k']:
                    break
        received = observation.get('received_monotonic')
        recent_id = None
        if selected and received is not None:
            recent = [(target, cues) for target, cues in pool
                      if self.robots.get(target['robot_id']) == target['source_id']
                      and target.get('received_monotonic') is not None
                      and abs(target['received_monotonic']-received) <= self.config['keyframe_seconds']*2]
            if recent:
                latest = min(recent, key=lambda pair: (abs(pair[0]['received_monotonic']-received), pair[0]['id']))
                recent_id = latest[0]['id']
                selected[recent_id] = latest
        ranked = sorted(selected.values(), key=priority)
        live = []
        for target, scores in ranked:
            candidate = self._proposal(observation, target, scores,
                    'recent_local_receipt_and_retrieval' if recent_id == target['id'] else 'retrieval')
            self.candidates[candidate['id']] = candidate
            live.append(candidate)
        budget = self.config['verifications_per_keyframe']
        if live and budget:
            schedule.turn += 1
            # First try a strong but not repeatedly exhausted target. When
            # available, the second slot usually goes to a contemporaneous view.
            # Every third round reserve one slot for an older *unchecked* pair
            # (every fourth with budget=1); no extra full verifier calls.
            older = None
            if schedule.turn % (4 if budget == 1 else 3) == 0 or (budget >= 2 and recent_id is None):
                older = self._next_backfill(current, exclude_frame=observation['id'])
            nearest = next((c for c in live[1:] if c['target'] == recent_id), None)
            jobs = ([older] if budget == 1 and older is not None else
                    [live[0]] + [c for c in (older, nearest) if c is not None] + live[1:])
            # Preserve the primary retrieval slot and the historical lane.
            # For budget=1 never displace the only discovery check.
            witness = None
            if self.config['witness_search'] and budget >= 2:
                if schedule.turn % 3 == 0:
                    # A moving rover may see the landmark for just this one
                    # capture. Reserve the lead, not today's historical slot.
                    self._deferred_witness = self._witness_nomination(observation, pool) if pool else None
                else:
                    witness = self._consume_deferred_witness()
                    if witness is None and pool:
                        witness = self._witness_nomination(observation, pool)
                    if witness is not None:
                        jobs.insert(1, witness)
            used = 0
            for c in jobs:
                if self._check_candidate(c, 'independent_overlap_search' if c is witness else 'historical_backfill' if c is older else
                                         'recent_capture' if c['target'] == recent_id else 'diverse_retrieval'):
                    used += 1
                if used >= budget:
                    break
        for c in live:
            if 'verification' not in c and budget:
                schedule.add(c)
        # Diagnostics are bounded; accepted constraints retain their complete evidence IDs.
        while len(self.candidates) > 300:
            self.candidates.pop(next(iter(self.candidates)))

    def _proposal(self, source, target, scores, basis):
        # Keep a retained review card's original orientation/ID when the
        # exploration lane rediscovers it from the opposite direction.
        for left, right in ((source, target), (target, source)):
            previous = self.candidates.get(identifier('candidate', left['id'], right['id']))
            if previous is not None:
                return previous
        times = [f.get('received_monotonic') for f in (source, target)]
        if self.match_events is not None:
            self.match_events.mark('proposed', source, target)
        return dict(id=identifier('candidate', source['id'], target['id']), source=source['id'], target=target['id'],
                    source_robot=source['robot_id'], target_robot=target['robot_id'],
                    source_submap=source['submap_id'], target_submap=target['submap_id'],
                    state='proposed', score=max(scores.values()), cues=scores, reason='retrieved_not_verified',
                    receipt_gap_s=None if None in times else abs(times[0]-times[1]), proposal_basis=basis)

    def _next_backfill(self, current, exclude_frame=None):
        schedule = self.verification_schedule
        deferred = schedule.historical(self.keyframes, current, exclude_frame=exclude_frame)
        if deferred is not None and schedule.backfilled % 4 != 3:
            return deferred
        # A bounded review list alone can never nominate a pair that all
        # semantic top lists skipped. Periodically search outside those lists.
        sources = [self.sessions[sid] for sid in sorted(current)]
        for a, b in schedule.explore(sources, self.keyframes, exclude_frame=exclude_frame):
            cues = self._scores(a, b)
            if cues:
                return self._proposal(a, b, cues, 'retained_trajectory_exploration')
        return deferred

    def _check_candidate(self, candidate, basis):
        schedule = self.verification_schedule
        candidate_id = candidate['id']
        observation, target = (self.keyframes[candidate[k]] for k in ('source', 'target'))
        if (pair_key(observation['id'], target['id']) in schedule.checked
                or observation['source_id'] != self.robots.get(observation['robot_id'])
                or target['source_id'] != self.robots.get(target['robot_id'])
                or observation['robot_id'] == target['robot_id']
                or observation['feature_space_id'] != target['feature_space_id']):
            return False
        # Every third unique check is eligible for one perspective-aware proposal
        # pass, only after the cheap native proposals have failed to seed a fit.
        # checked is persisted: dashboard polls, duplicates and replay do not
        # reset this budget. This changes neither the pair quota nor the gates.
        mode = 'perspective' if self.config['perspective_checks'] and len(schedule.checked) % 3 == 2 else 'auto'
        verification = self._verify_pair(observation, target, mode)
        candidate['verification_mode'] = mode
        if verification['ok'] and self.config['material_contradiction_veto']:
            conflict = material_contradiction(target,observation,verification['T_target_source'])
            verification = dict(verification,material_check='contradiction' if conflict else 'no_veto')
            if conflict:
                # Preserve the measured transform for inspection, not as a graph factor.
                verification.update(ok=False,reason='cross_view_material_conflict',verification_stage='material_check')
        if self.match_events is not None:
            self.match_events.mark('checked', observation, target)
        schedule.mark(observation, target)
        if basis == 'historical_backfill':
            schedule.backfilled += 1
        candidate.update(verification=plain(verification), verification_basis=basis, reason=verification['reason'])
        # Bring an older item back to the review window with its original ID.
        self.candidates.pop(candidate_id, None)
        self.candidates[candidate_id] = candidate
        if not verification['ok']:
            candidate['state'] = 'rejected'
            return True
        a, b = self.submaps[observation['submap_id']], self.submaps[target['submap_id']]
        measurement = np.linalg.inv(b['T_local_submap']) @ target['T_local_camera'] @ verification['T_target_source'] @ np.linalg.inv(observation['T_local_camera']) @ a['T_local_submap']
        local_relation = target['T_local_camera'] @ verification['T_target_source'] @ np.linalg.inv(observation['T_local_camera'])
        edge = dict(id=candidate_id, source=a['id'], target=b['id'], source_frame=observation['id'], target_frame=target['id'],
                    T_target_source=measurement, T_targetlocal_sourcelocal=local_relation,
                    T_targetcamera_sourcecamera=verification['T_target_source'].copy(),
                    kind='loop', state='verified', active=False, corroborations=1,
                    translation_sigma=verification['translation_sigma'], rotation_sigma=verification['rotation_sigma'],
                    verification_quality=quality_summary(verification),
                    provenance='rgbd_'+verification.get('seed_method', 'depth_ransac'),
                    matcher=verification.get('matcher'), source_session=observation['source_id'], target_session=target['source_id'])
        self.constraints[candidate_id] = edge
        candidate.update(state='verified', constraint_id=candidate_id)
        if self.match_events is not None:
            self.match_events.mark('verified', observation, target, verification['T_target_source'])
        self._corroborate(edge)
        return True

    def _verify_pair(self, observation, target, mode):
        return verify_rgbd(observation, target, min_inliers=self.config['min_visual_inliers'],
                           min_overlap=self.config['min_overlap'], max_rmse=self.config['max_registration_rmse'],
                           **({'matcher_mode': mode} if mode != 'auto' else {}))

    def backfill_one(self):
        """Spend at most one verifier call on current-session deferred evidence.

        The live owner may call this on its rate-limited idle path. Snapshots,
        ordinary replay reads and operator commands never run it implicitly.
        """
        if not self.config['verifications_per_keyframe'] or self.config['retrieval_mode'] in RESEARCH_MODES:
            return False
        c = self._next_backfill(set(self.robots.values()))
        if c is None or not self._check_candidate(c, 'historical_backfill'):
            return False
        if c['verification']['ok']:
            self._optimize()
            self._update_entities()
        while len(self.candidates) > 300:
            self.candidates.pop(next(iter(self.candidates)))
        self.revision += 1
        self._persist_state()
        return True

    def _corroborate(self, edge):
        # Check alternative explanations *before* comparing this measurement with
        # the incumbent. Otherwise every genuine challenger is lost at the gate.
        if not self.config['shadow_mode'] and self._reconsider_alignment(edge):
            return
        first = self.keyframes[edge['source_frame']]
        second = self.keyframes[edge['target_frame']]
        witnesses = [edge]
        # Count outcomes of this comparison, not a recomputation on dashboard
        # polls. The trigger alone is never an independent witness.
        disagree = same_view = 0
        for previous in self.constraints.values():
            if previous is edge or previous.get('kind') != 'loop' or previous.get('state') == 'rejected':
                continue
            same = (previous.get('source_session'), previous.get('target_session')) == (edge['source_session'], edge['target_session'])
            reverse = (previous.get('target_session'), previous.get('source_session')) == (edge['source_session'], edge['target_session'])
            if not same and not reverse:
                continue
            relation = np.asarray(previous['T_targetlocal_sourcelocal'])
            if reverse:
                relation = np.linalg.inv(relation)
            distance, angle = pose_delta(relation, edge['T_targetlocal_sourcelocal'])
            if distance > self.config['transform_agreement_translation'] or angle > math.radians(self.config['transform_agreement_rotation_deg']):
                disagree += 1
                continue
            old_source, old_target = previous['source_frame'], previous['target_frame']
            if reverse:
                old_source, old_target = old_target, old_source
            # A changed, pose-supported view on either rover supplies a new
            # observation, independent of which rover triggered retrieval.
            if not (self._distinct_views(self.keyframes[old_source], first) or
                    self._distinct_views(self.keyframes[old_target], second)):
                same_view += 1
                continue
            witnesses.append(previous)
        distinct = len(witnesses) - 1
        edge['corroboration_check'] = dict(trigger_edge=edge['id'], source_robot=first['robot_id'],
            target_robot=second['robot_id'], source_session=edge['source_session'], target_session=edge['target_session'],
            shadow_mode=self.config['shadow_mode'], compared=disagree+same_view+distinct,
            disagree=disagree, same_view=same_view, distinct=distinct)
        if len(witnesses) >= 2:
            for witness in witnesses:
                witness.update(corroborations=max(witness.get('corroborations', 1), len(witnesses)))
                if witness.get('active') or witness.get('operator_decision'):
                    continue  # Only a group decision may retire a live automatic edge.
                if witness.get('state') != 'accepted':
                    witness['state'] = 'corroborated'
                if not self.config['shadow_mode'] and not witness.get('operator_decision'):
                    if self._alignment_compatible(witness):
                        if self.match_events is not None and not witness.get('active'):
                            self.match_events.mark('auto_accepted', self.keyframes[witness['source_frame']],
                                                   self.keyframes[witness['target_frame']],
                                                   witness['T_targetcamera_sourcecamera'])
                        witness.update(active=True, state='accepted')
                    else:
                        witness.update(active=False, state='conflicting', reason='disagrees_with_accepted_alignment')
                if witness['id'] in self.candidates:
                    self.candidates[witness['id']]['state'] = witness['state']

    @staticmethod
    def _revision_key(sessions):
        return ':'.join(sorted(sessions))

    def _revision_pin(self, sessions):
        """Do not overrule an operator or an independent graph path with a two-rover vote."""
        pair = set(sessions)
        neighbors = {}
        for e in self.constraints.values():
            if not e.get('active') or e['kind'] not in ('loop', 'anchor'):
                continue
            if e['kind'] == 'anchor':
                left, right = (self.submaps[e[k]]['source_id'] for k in ('source', 'target'))
            else:
                left, right = e.get('source_session'), e.get('target_session')
                if not left or not right:
                    continue
            if {left, right} == pair:
                if e['kind'] == 'anchor' or e.get('operator_decision'):
                    return 'operator_pinned_alignment'
                continue
            neighbors.setdefault(left,set()).add(right)
            neighbors.setdefault(right,set()).add(left)
        visited, todo = set(), [sessions[0]]
        while todo:
            n = todo.pop()
            if n == sessions[1]:
                return 'independent_graph_path_present'
            if n not in visited:
                visited.add(n)
                todo.extend(neighbors.get(n, set())-visited)
        return None

    def _reconsider_alignment(self, edge):
        """Update a single session pair, under the ingest lock; snapshots never vote."""
        sessions = sorted((edge['source_session'], edge['target_session']))
        if not set(sessions) <= set(self.robots.values()):
            return False
        key = self._revision_key(sessions)
        prior = self._revision_pairs.get(key)
        pin = self._revision_pin(sessions)
        if pin:
            # An explicit anchor may be cleared later. Preserve any unresolved hold.
            return False
        loops = {k: e for k, e in self.constraints.items() if e['kind']=='loop' and
                 {e['source_session'], e['target_session']} == set(sessions)}
        old = {k for k, e in loops.items() if e.get('active')}
        if not old and not (prior and prior['hold']):
            return False  # First-time promotion is still handled by corroboration.
        comparison_frames = self.keyframes
        if self.config['encounter_local_constraints'] and not old and prior and prior['hold']:
            recovered=encounter_recovery(self,edge,loops,prior.get('suspended_encounter'))
            if recovered:
                # The original singleton challenger could not disambiguate
                # drift from aliasing. Both sites now pass disjoint RGB-D
                # cycles; reactivate only their four measured witnesses.
                confirmed=(*recovered[0],*recovered[1])
                self._accept_encounter(loops,confirmed,sessions,'prospective_encounter_recovery')
                self._revision_pairs[key]=dict(prior,action='keep',hold=False,pending=None,
                    suspended_encounter=None,reason='prospective_encounter_recovery',
                    incumbent_witnesses=list(confirmed),selected=list(confirmed))
                return True
        if self.config['encounter_local_constraints'] and old and not (prior and prior['hold']):
            if not self._alignment_compatible(edge):
                pair = encounter_certificate(self, edge, loops)
                if pair:
                    self._accept_encounter(loops,pair,sessions,'independent_encounter_rgbd_cycle')
                    return True
            # Compare rivals against a piecewise trajectory once multiple
            # encounters have supplied independent measurements. This changes
            # only the coordinate convention of the test; operator holds and
            # the original withdrawal/switch policy remain available.
            seed = encounter_seed(self, loops)
            if seed:
                comparison_frames = {k:dict(self.keyframes[k],T_local_camera=v) for k,v in seed.items()}
        decision = decide_revision(comparison_frames, loops, sessions, prior)
        if self.config['encounter_local_constraints'] and decision['hold']:
            if prior and prior.get('suspended_encounter'):
                decision['suspended_encounter']=prior['suspended_encounter']
            elif decision['action']=='withdraw' and 2<=len(old)<=32:
                decision['suspended_encounter']=dict(edges=sorted(old),watermark={s:max(
                    self.keyframes[k]['stamp_ns'] for k in self.sessions[s]['keyframe_ids']) for s in sessions})
        self._revision_pairs[key] = decision
        action = decision['action']
        if action == 'keep':
            return decision['hold']
        selected = set(decision['selected']) if action == 'switch' else set()
        if action not in ('switch', 'withdraw') or not selected <= loops.keys() or any(
                loops[k].get('operator_decision') or loops[k]['state']=='rejected' for k in selected):
            raise ValueError('Invalid revision of a source-owned verified alignment')
        for k in sorted((old - selected) | selected):
            active = k in selected
            e = loops[k]
            e.update(active=active, state='accepted' if active else 'conflicting',
                     reason='selected_by_alignment_revision' if active else 'superseded_by_alignment_revision')
            if k in self.candidates:
                self.candidates[k].update(state=e['state'], reason=e['reason'])
            if active and k not in old and self.match_events is not None:
                self.match_events.mark('auto_accepted', self.keyframes[e['source_frame']],
                                       self.keyframes[e['target_frame']], e['T_targetcamera_sourcecamera'])
        entry = dict(action=action, reason=decision['reason'], sessions=sessions,
                     incumbent_support=decision['incumbent_support'], challenger_support=decision['challenger_support'],
                     removed=len(old-selected), added=len(selected-old), trigger_edge=edge['id'],
                     revision=self.revision+1, time=time.time())
        self._revision_history.append(entry)
        self._event('alignment_revision', 'Automatic alignment '+('withdrawn' if action=='withdraw' else 'replaced'),
                    **{k:v for k,v in entry.items() if k != 'time'})
        self._preview_key = None
        return True  # Do not re-activate the losing family in this verification pass.

    def _accept_encounter(self,loops,ids,sessions,reason):
        for eid in ids:
            w=loops[eid]
            w.update(active=True,state='accepted',corroborations=max(2,w['corroborations']),
                     reason=reason,encounter_witnesses=list(ids))
            if eid in self.candidates:
                self.candidates[eid].update(state='accepted',reason=reason)
            if self.match_events is not None:
                self.match_events.mark('auto_accepted',self.keyframes[w['source_frame']],
                                       self.keyframes[w['target_frame']],w['T_targetcamera_sourcecamera'])
        self._event('encounter_constraints','Accepted independently measured encounter constraints',
                    sessions=sessions,edges=list(ids),reason=reason)

    def _revision_summary(self):
        if self._revision_view and self._revision_view[0] == self.revision:
            return self._revision_view[1]
        current = sorted(self.robots.values())
        pairs = []
        for i, left in enumerate(current):
            for right in current[i+1:]:
                s = [left, right]
                decision = self._revision_pairs.get(self._revision_key(s), {})
                pin = self._revision_pin(s)
                active = any(e['kind']=='loop' and e.get('active') and
                             {e.get('source_session'),e.get('target_session')}==set(s) for e in self.constraints.values())
                status = ('pinned' if pin else 'withdrawn' if decision.get('hold') else
                          'switched' if active and decision.get('action')=='switch' else
                          'challenged' if active and decision.get('challenged') else
                          'stable' if active else 'waiting')
                pairs.append(dict(sessions=s, status=status, reason=pin or decision.get('reason', ''),
                    incumbent_support=decision.get('incumbent_support'),
                    challenger_support=decision.get('challenger_support')))
        history = [h for h in self._revision_history if set(h['sessions']) <= set(current)]
        summary = revision_summary(pairs, history)
        self._revision_view = self.revision, summary
        return summary

    def _alignment_compatible(self, edge):
        if self.config['encounter_local_constraints']:
            loops={k:e for k,e in self.constraints.items() if e['kind']=='loop'}
            seed=encounter_seed(self,loops)
            i,j=edge['target_frame'],edge['source_frame']
            if i in seed and j in seed:
                d,a=pose_delta(np.linalg.inv(seed[i])@seed[j],edge['T_targetcamera_sourcecamera'])
                return d<=self.config['transform_agreement_translation'] and a<=math.radians(self.config['transform_agreement_rotation_deg'])
        for previous in self.constraints.values():
            if previous is edge or not previous.get('active') or previous.get('kind') != 'loop':
                continue
            same = (previous.get('source_session'), previous.get('target_session')) == (edge['source_session'], edge['target_session'])
            reverse = (previous.get('target_session'), previous.get('source_session')) == (edge['source_session'], edge['target_session'])
            if same or reverse:
                relation = np.asarray(previous['T_targetlocal_sourcelocal'])
                distance, angle = pose_delta(np.linalg.inv(relation) if reverse else relation, edge['T_targetlocal_sourcelocal'])
                if distance > self.config['transform_agreement_translation'] or angle > math.radians(self.config['transform_agreement_rotation_deg']):
                    return False
        a, b = self.submaps[edge['source']], self.submaps[edge['target']]
        if a['aligned'] and b['aligned']:
            expected = np.linalg.inv(b['T_world_submap']) @ a['T_world_submap']
            distance, angle = pose_delta(expected, edge['T_target_source'])
            if distance > self.config['transform_agreement_translation'] or angle > math.radians(self.config['transform_agreement_rotation_deg']):
                return False
        return True

    def _optimize(self):
        self._revision_view = None
        self._preview_key = None  # Graph changes, including reject/undo, can leave edge count unchanged.
        reference = self.sessions.get(self.reference_session, {})
        roots = reference.get('keyframe_ids', [])
        if not roots:
            return
        active = []
        # Native pose nodes are keyframes, including poses *inside* each packet.
        # Submap membership and source-owned surface identities never change.
        for source in self.sessions.values():
            for previous_id, current_id in zip(source['keyframe_ids'], source['keyframe_ids'][1:]):
                previous, current = self.keyframes[previous_id], self.keyframes[current_id]
                relative = np.linalg.inv(previous['T_local_camera']) @ current['T_local_camera']
                distance, angle = pose_delta(previous['T_local_camera'], current['T_local_camera'])
                active.append(dict(source=current_id, target=previous_id, T_target_source=relative,
                    kind='odometry', translation_sigma=.05+distance*.15,
                    rotation_sigma=math.radians(3)+angle*.2))
        for edge in self.constraints.values():
            if not edge.get('active') or edge['kind'] == 'odometry':
                continue
            if edge['kind'] == 'loop':
                a, b = edge['source_frame'], edge['target_frame']
                if a not in self.keyframes or b not in self.keyframes:
                    continue
                measurement = edge.get('T_targetcamera_sourcecamera')
                if measurement is None:  # Earlier evidence stores use submap-relative loops.
                    first, second = self.keyframes[a], self.keyframes[b]
                    measurement = (np.linalg.inv(second['T_local_camera']) @ self.submaps[edge['target']]['T_local_submap']
                        @ np.asarray(edge['T_target_source']) @ np.linalg.inv(self.submaps[edge['source']]['T_local_submap']) @ first['T_local_camera'])
            else:  # A supplied local-frame alignment anchors packet origin keyframes.
                a = self.submaps[edge['source']]['keyframe_ids'][0]
                b = self.submaps[edge['target']]['keyframe_ids'][0]
                measurement = edge['T_target_source']
            active.append(dict(edge, source=a, target=b, T_target_source=measurement))
        # Initialize newly connected components using edge relations before optimization.
        known = {roots[0]}
        poses = {roots[0]: self.keyframes[roots[0]]['T_local_camera'].copy()}
        while True:
            before = len(known)
            for edge in active:
                a, b, z = edge['source'], edge['target'], np.asarray(edge['T_target_source'])
                if b in known and a not in known:
                    poses[a] = poses[b] @ z; known.add(a)
                elif a in known and b not in known:
                    poses[b] = poses[a] @ np.linalg.inv(z); known.add(b)
            if before == len(known):
                break
        relevant = [edge for edge in active if edge['source'] in known and edge['target'] in known]
        if self.config['encounter_local_constraints']:
            seed=encounter_seed(self,{k:e for k,e in self.constraints.items() if e['kind']=='loop'})
            poses.update({k:v for k,v in seed.items() if k in known})
        optimized, self.graph_status = optimize_pose_graph(poses, relevant, fixed=[roots[0]], iterations=4)
        # A session-origin disagreement can be local trajectory drift. Re-test the
        # original measured loop against the *baseline* solve, not last update's
        # corrected world poses. This cannot initialize a new map or persist a
        # previously rejected link. Re-evaluate from scratch even after undo.
        extra = []
        if self.config['rendezvous_registration'] and not self.config['shadow_mode']:
            for eid in RendezvousRegistration(self, poses=optimized).validated_edges():
                edge = self.constraints[eid]
                a, b = edge['source_frame'], edge['target_frame']
                if a in optimized and b in optimized:
                    extra.append(dict(edge, source=a, target=b, T_target_source=edge['T_targetcamera_sourcecamera']))
        if extra:
            optimized, self.graph_status = optimize_pose_graph(optimized, relevant + extra, fixed=[roots[0]], iterations=4)
        self.graph_status['rendezvous_refinement_edges'] = [edge['id'] for edge in extra]
        rebuilt = corrected = 0
        for submap in self.submaps.values():
            origin = submap['keyframe_ids'][0]
            submap['aligned'] = origin in optimized
            submap['T_world_submap'] = optimized.get(origin, submap['T_local_submap']).copy()
            changed = False
            for key in submap['keyframe_ids']:
                frame = self.keyframes[key]
                raw = np.linalg.inv(submap['T_local_submap']) @ frame['T_local_camera']
                relative = np.linalg.inv(submap['T_world_submap']) @ optimized[key] if key in optimized else raw
                changed |= not np.allclose(relative, frame.get('T_submap_camera', raw), atol=1e-6)
                corrected += not np.allclose(relative, raw, atol=1e-4)
                frame['T_submap_camera'] = relative
            if changed:
                self._rebuild_submap(submap)
                rebuilt += 1
        self.graph_status.update(corrected_internal_keyframes=int(corrected), rebuilt_submaps=rebuilt)

    def _entity_evidence(self):
        primary, supplemental, floors, walls, compact = {}, {}, {}, {}, {}
        wall_counts={}
        compact_counts = {}
        self.inferred_memberships = delayed_memberships(self.keyframes.values())
        # Index existing surface references, not duplicate clouds. Transform
        # only the selected captures, using this solve's current optimized poses.
        capture_poses, view_pairs, source_latest = {}, {}, {}
        def distinct(left, right):
            key=(left,right)
            if key not in view_pairs:
                view_pairs[key]=self._distinct_views(self.keyframes[left], self.keyframes[right])
            return view_pairs[key]
        for frame in reversed(list(self.keyframes.values())):
            submap = self.submaps[frame['submap_id']]
            if not submap['aligned']:
                continue
            relative = frame.get('T_submap_camera')
            if relative is None:
                relative = np.linalg.inv(submap['T_local_submap']) @ frame['T_local_camera']
            camera_world = submap['T_world_submap'] @ relative
            capture_poses[frame['id']] = camera_world
            source = (frame['robot_id'], frame['session_id'])
            source_latest[source] = max(frame['stamp_ns'], source_latest.get(source, frame['stamp_ns']))
            for surface in frame['surfaces']:
                local_id = surface['entity_id']
                if local_id is None:
                    local_id = self.inferred_memberships.get((frame['id'], str(surface['local_id'])))
                if local_id is None or surface['quality'] < .3:
                    continue
                uid = identifier('entity', frame['robot_id'], frame['session_id'], local_id)
                is_mask = str(local_id).startswith('mask:')
                is_floor = str(local_id).startswith('floor:')
                is_wall = str(local_id).startswith('wall:')
                is_compact = str(local_id).startswith('mask:part:')
                if is_compact and (not self.config['compact_part_links'] or
                        self.robots.get(frame['robot_id'])!=frame['source_id']):
                    continue
                if is_floor and (not self.config['structural_floor'] or
                        self.robots.get(frame['robot_id'])!=frame['source_id']):
                    continue
                entities = supplemental if is_mask else primary
                limit=self.config['max_entities']//3 if is_mask else self.config['max_entities']
                if is_floor:
                    entities, limit = floors, 16
                if is_wall:
                    if not self.config['structural_walls'] or self.robots.get(frame['robot_id'])!=frame['source_id']:continue
                    entities,limit=walls,128
                    if uid not in walls:
                        if wall_counts.get(source,0)>=64:continue
                        wall_counts[source]=wall_counts.get(source,0)+1
                if is_compact:
                    entities, limit = compact, 256
                    if uid not in compact:
                        if compact_counts.get(source,0)>=128:continue
                        compact_counts[source]=compact_counts.get(source,0)+1
                if uid not in entities and len(entities) >= limit:
                    continue
                entry = entities.setdefault(uid, dict(id=uid, robot_id=frame['robot_id'], session_id=frame['session_id'],
                    local_id=local_id, points=[], dino=[], clip=[], frames=[], captures={}, witness_points={}, witness_appearance={}, witness_surfaces={}, feature_space_id=frame['feature_space_id']))
                if frame['feature_space_id'] != entry['feature_space_id']:
                    continue
                if (not self.config['entity_view_diversity'] and len(entry['captures']) >= 5
                        and frame['id'] not in entry['captures']):
                    continue
                entry['captures'].setdefault(frame['id'], []).append(surface)
        # Measurement-only local tracks must never evict the original E identities.
        room=self.config['max_entities']-len(primary)
        entities={**primary,**dict(list(supplemental.items())[:room]),**floors,**compact,**walls}
        for entry in entities.values():
            captures = entry.pop('captures')
            entry['frames'] = entity_frame_window(captures, distinct, self.config['entity_view_diversity'])
            if self.config['entity_view_diversity']:
                # Preserve a separate newest-only negative check. Historical witnesses
                # should not overrule two fresh, distinct observations at different
                # places. Inferred IDs or a missing view cannot be used as a veto.
                recent = []
                latest = source_latest[entry['robot_id'],entry['session_id']]
                for fid in list(captures)[:5]:
                    f = self.keyframes[fid]
                    if not 0 <= latest - f['stamp_ns'] <= 30_000_000_000:
                        continue
                    direct = [s['points_camera'] for s in captures[fid] if s['entity_id'] == entry['local_id']]
                    if direct:
                        recent.append((fid, f['stamp_ns'], transform(np.vstack(direct), capture_poses[fid]),
                                       f.get('received_monotonic')))
                entry['recent_support'] = recent_entity_support(recent, distinct=distinct,
                        source_latest_ns=latest)
            for fid in entry['frames']:
                clouds, surface_ids, witness = [], [], dict(dino=[], clip=[])
                for surface in captures[fid]:
                    points = transform(surface['points_camera'], capture_poses[fid])
                    clouds.append(points)
                    entry['points'].append(points)
                    surface_ids.append(surface['local_id'])
                    for name in ('dino', 'clip'):
                        if surface[name] is not None:
                            entry[name].append(surface[name])
                            witness[name].append(surface[name])
                entry['witness_points'][fid] = clouds
                entry['witness_surfaces'][fid] = surface_ids
                entry['witness_appearance'][fid] = witness
            for witness in entry['witness_appearance'].values():
                for name, values in witness.items():
                    witness[name] = unit(np.mean(values, axis=0)) if values and all(v.shape == values[0].shape for v in values) else None
            entry['witness_points'] = {k:voxel_sample(np.vstack(clouds), size=.05, limit=180)[0]
                                       for k,clouds in entry['witness_points'].items()}
            entry['points'], _ = voxel_sample(np.vstack(entry['points']), size=.06, limit=400)
            for name in ('dino', 'clip'):
                values = entry[name]
                entry[name] = unit(np.mean(values, axis=0)) if values and all(v.shape == values[0].shape for v in values) else None
        return entities

    def _paired_witness(self, a, b):
        """Which actual capture pairs agree in appearance AND spatial support?

        Pooled geometry can overlap even when each constituent surface only
        grazes a different part of a neighboring object. Recheck a finer
        contact patch in the bounded five-capture window of each member.
        """
        slots, substantiated = [], []
        radius = .5*self.config['entity_distance']
        for fa, ca in a['witness_points'].items():
            for fb, cb in b['witness_points'].items():
                if min(len(ca),len(cb)) < 3:
                    continue
                da,db = a['witness_appearance'][fa],b['witness_appearance'][fb]
                sim = cosine(da['dino'],db['dino'])
                sem = cosine(da['clip'],db['clip'])
                if sim is None or sim < self.config['entity_dino_similarity'] or (
                        sem is not None and sem < self.config['entity_clip_similarity']):
                    continue
                delta = ca[:,None,:]-cb[None,:,:]
                square = np.einsum('ijk,ijk->ij',delta,delta)
                fine = (square.min(axis=1) < radius**2, square.min(axis=0) < radius**2)
                close = min(float(m.mean()) for m in fine)
                matched = min(int(m.sum()) for m in fine)
                if matched < 3 or close < self.config['entity_overlap']:
                    continue
                slots.append((fa,fb,close))
                if matched >= 6:
                    substantiated.append(slots[-1])
        independent = any(self._distinct_views(self.keyframes[left],self.keyframes[left2]) and
                          self._distinct_views(self.keyframes[right],self.keyframes[right2])
                          for i,(left,right,_) in enumerate(substantiated)
                          for left2,right2,_ in substantiated[:i] if left != left2 and right != right2)
        return slots,independent

    def _update_entities(self):
        self.floor_patch_overlaps = []
        entities = self._entity_evidence()
        # Independent local hypotheses get a separate budget and require
        # reprojection, so don't enumerate them in the coarse native pair loop.
        values = [e for e in entities.values() if not e['local_id'].startswith(('mask:', 'floor:', 'wall:'))]
        observed = set()
        retained_over={}
        competing={}
        previous_rgbd={lid for lid,link in self.entity_links.items() if link.get('active')
                       and link.get('first_capture_rgbd_witnesses') and not link.get('operator_decision')}
        protected=previous_rgbd|{lid for lid,link in self.entity_links.items() if link.get('active')
                                 and link.get('confirmation_method') not in (None,'paired_geometry_and_appearance')}
        # Diagnose an existing decision without materializing every rejected
        # candidate or overwriting its last verified witness examples.
        blocked = {}
        for index, a in enumerate(values):
            for b in values[index+1:]:
                if a['robot_id'] == b['robot_id'] or a['feature_space_id'] != b['feature_space_id']:
                    continue
                pair = sorted((a['id'], b['id']))
                link_id = identifier('entity_link', *pair)
                if link_id in self.entity_exclusions:
                    continue
                known = link_id in self.entity_links
                separation = np.linalg.norm(np.median(a['points'], axis=0)-np.median(b['points'], axis=0))
                if separation > 1.5:
                    if known: blocked[link_id] = f"Current support centers are {separation:.2f} m apart (limit 1.50 m)."
                    continue
                if self.config['entity_view_diversity'] and direct_entity_contradiction(
                        a.get('recent_support'), b.get('recent_support')):
                    if known: blocked[link_id] = "Repeated recent observations place these compact objects in different locations."
                    continue
                appearance, semantic = cosine(a['dino'], b['dino']), cosine(a['clip'], b['clip'])
                if appearance is None or appearance < self.config['entity_dino_similarity']:
                    if known: blocked[link_id] = "Current DINO appearance evidence is missing or below the matching threshold."
                    continue
                if semantic is not None and semantic < self.config['entity_clip_similarity']:
                    if known: blocked[link_id] = "Current CLIP evidence falls below the semantic matching threshold."
                    continue
                forward, _ = nearest(a['points'], b['points'])
                reverse, _ = nearest(b['points'], a['points'])
                overlap = min(float((forward < self.config['entity_distance']).mean()), float((reverse < self.config['entity_distance']).mean()))
                if overlap < self.config['entity_overlap']:
                    if known: blocked[link_id] = f"Current 3-D overlap is {overlap:.0%} (minimum {self.config['entity_overlap']:.0%})."
                    continue
                captures,independent = self._paired_witness(a,b)
                if not captures:
                    if known: blocked[link_id] = "No current capture pair passes both the fine 3-D overlap and appearance checks."
                    continue
                if (not independent and known and self.entity_links[link_id].get('confirmation_method') in ('capture_rgbd','registered_held_view')):
                    blocked[link_id] = "The earlier RGB-D identity needs a current independent pair of witnesses."
                    continue
                observed.add(link_id)
                witnesses = sorted({k for left,right,_ in captures for k in (left,right)})
                link = self.entity_links.get(link_id, dict(id=link_id, members=pair, state='proposed', active=False,
                                                         provenance='aligned_geometry_and_appearance', witnesses=[]))
                link.update(dino=appearance, clip=semantic, overlap=overlap, confidence=min(appearance, overlap), witnesses=witnesses)
                link.update(capture_pairs=len(captures), best_capture_overlap=max(c[2] for c in captures),
                            independently_corroborated=independent)
                if independent: link['confirmation_method'] = 'paired_geometry_and_appearance'
                # A set of contributing frames is not a list of matching pairs.
                # Keep the actual pair and the observed surfaces as of this
                # decision, including on suspension. Never store a second image.
                capture_examples = []
                for fa, fb, fine in captures:
                    da, db = a['witness_appearance'][fa], b['witness_appearance'][fb]
                    capture_examples.append(dict(frames=[fa, fb] if pair[0] == a['id'] else [fb, fa],
                                                 fine_overlap=float(fine), dino=cosine(da['dino'], db['dino'])))
                link['capture_examples'] = sorted(capture_examples, key=lambda row:(-row['fine_overlap'],row['frames']))[:25]
                link['witness_surfaces'] = {e['id']:{k:v for k,v in e['witness_surfaces'].items() if k in witnesses} for e in (a,b)}
                if independent and link['state'] not in ('rejected', 'accepted'):
                    link['state'] = 'corroborated'
                    if not self.config['shadow_mode']:
                        link.update(active=True, state='accepted')
                self.entity_links[link_id] = link
        if any(self.config[k] for k in ('object_rgbd_certificates','structural_floor','structural_walls','compact_part_links','registered_held_view')):
            # Confirms *existing local entity IDs*. No scorer, simulation object names,
            # proposal-only map transform, or painting a whole ambiguous region.
            occupied = {}
            for lid in sorted(observed):
                if self.entity_links[lid]['active']:
                    for uid in self.entity_links[lid]['members']:occupied.setdefault(uid,set()).add(lid)
            def primary_members():
                return [self.entity_links[lid]['members'] for lid in sorted({k for ids in occupied.values() for k in ids})]
            # Ordinary associations keep their existing memory and verification
            # budgets. Only then can the foreground-part pass use unoccupied IDs.
            def certificates():
                nonwall={k:e for k,e in entities.items() if not e['local_id'].startswith('wall:')}
                if self.config['object_rgbd_certificates']:
                    objects={k:e for k,e in nonwall.items() if not e['local_id'].startswith(('floor:','mask:part:'))}
                    claims={tuple(pair) for pair in primary_members()} if previous_rgbd else set()
                    yield from object_certificates(self, objects,native_claims=claims)
                if self.config['structural_floor']:
                    from collab_floor_tracks import floor_certificates
                    def report_overlap(e):
                        # Retain measured witnesses only: never added to
                        # observed, occupied, entity_links or shared groups.
                        members = e['members']
                        lid = identifier('entity_link', *members)
                        if (len(self.floor_patch_overlaps) >= 16 or lid in self.entity_exclusions or
                                self.entity_links.get(lid, {}).get('state') == 'rejected'):
                            return
                        self.floor_patch_overlaps.append(dict(
                            members=list(members), robot_ids=[nonwall[u]['robot_id'] for u in members],
                            local_ids=[nonwall[u]['local_id'] for u in members],
                            reason='competing_floor_footprints', overlap=e['overlap'], capture_pairs=e['capture_pairs'],
                            capture_examples=[dict(frames=list(x['frames']),fine_overlap=x['fine_overlap'])
                                              for x in e['capture_examples'][:2]]))
                    yield from floor_certificates(self, nonwall, primary_members=primary_members(), overlap_sink=report_overlap)
                if self.config['compact_part_links']:
                    from collab_compact_links import compact_certificates
                    yield from compact_certificates(self, nonwall, set(occupied))
                if self.config['registered_held_view']:
                    from collab_registered_links import registered_certificates
                    yield from registered_certificates(self, nonwall, set(occupied))
                if self.config['structural_walls']:
                    from collab_wall_tracks import wall_certificates
                    yield from wall_certificates(self, entities, primary_members=primary_members())
            for evidence in certificates():
                left,right = evidence['members']
                lid = identifier('entity_link',left,right)
                link = self.entity_links.get(lid)
                if (lid in self.entity_exclusions or (link and link.get('state')=='rejected')
                        or direct_entity_contradiction(entities[left].get('recent_support'),entities[right].get('recent_support'))):
                    continue
                conflicts=(occupied.get(left,set())|occupied.get(right,set()))-{lid}
                if conflicts:
                    if (self.config['shadow_mode'] or not reverified_incumbent(lid,(left,right),evidence,conflicts,
                            previous_rgbd,protected,self.entity_links,entities)):
                        if link is None:
                            # A verified but occupied alternative is useful in
                            # the inspector. It never grants a shared ID.
                            link=dict(evidence,id=lid,state='proposed',active=False,
                                      provenance='competing_current_certificate')
                            self.entity_links[lid]=link
                        if not link['active']:observed.discard(lid)
                        competing[lid]=sorted(conflicts)
                        owners=', '.join(k+(' (operator accepted)' if self.entity_links[k].get('operator_decision') else '')
                                         for k in sorted(conflicts))
                        blocked[lid]=f"Current certificate conflicts with occupied local endpoint(s): {owners}."
                        continue
                    retained_over[lid]=sorted(conflicts)
                    for rival in conflicts:
                        observed.discard(rival)
                        competing[rival]=[lid]
                        blocked[rival]=f"Current RGB-D comparison favors the reverified link {lid} over this pooled match."
                        for uid in self.entity_links[rival]['members']:
                            occupied[uid].discard(rival)
                            if not occupied[uid]:del occupied[uid]
                if lid in observed and link.get('independently_corroborated'):
                    continue
                if link is None:
                    link = dict(id=lid, state='corroborated', active=False)
                    self.entity_links[lid] = link
                floor = all(entities[k]['local_id'].startswith('floor:') for k in (left,right))
                method='floor_rgbd' if floor else evidence.get('confirmation_method','capture_rgbd')
                link.update(evidence, provenance=('footprint_and_measured_floor_overlap' if floor else
                            'registered_overlapping_wall_faces' if method=='wall_rgbd' else 'bidirectional_capture_rgbd_and_appearance'),
                            confirmation_method=method)
                if not self.config['shadow_mode']:
                    # Preserve the two immutable witness measurements at first
                    # automatic activation. Do not backfill older or manually
                    # accepted links with evidence from a later solve.
                    if (method=='capture_rgbd' and not link['active'] and not link.get('operator_decision')
                            and 'first_capture_rgbd_witnesses' not in link):
                        examples=evidence.get('capture_examples',())
                        if len(examples)==2 and all('median_residual_m' in w for w in examples):
                            link['first_capture_rgbd_witnesses']=[
                                dict(frames=list(w['frames']),median_residual_m=list(w['median_residual_m']))
                                for w in examples]
                    link.update(state='accepted', active=True)
                elif not link['active']:
                    link['state'] = 'corroborated'
                observed.add(lid)
                if link['active']:
                    for uid in (left,right):occupied.setdefault(uid,set()).add(lid)
        # A missing entity is not negative evidence. Lack of *alignment* suspends links.
        for link in self.entity_links.values():
            # Narrow matcher comparison rows are per-solve inputs. Store only
            # decisions and link references, not an ever-growing rival roster.
            link.pop('weaker_native_claims',None)
            if link['id'] in competing:
                link['competing_link_ids']=competing[link['id']]
            else:
                link.pop('competing_link_ids',None)
            if link['id'] in retained_over:
                link['retained_over_native_claims']=retained_over[link['id']]
            else:
                link.pop('retained_over_native_claims',None)
            link['alignment_valid'] = all(member in entities for member in link['members'])
            link['compatible_current'] = link['id'] in observed if link['alignment_valid'] else None
            if link['alignment_valid'] and not link['compatible_current']:
                link['reason'] = blocked.get(link['id'], 'No eligible current paired evidence.') + ' Historical decision retained.'
            elif link['compatible_current']:
                link.pop('reason',None)
        groups = {uid: {uid} for uid in entities}
        for link in self.entity_links.values():
            if not link.get('active') or not link.get('alignment_valid') or not link.get('compatible_current'):
                continue
            left, right = link['members']
            union = groups[left] | groups[right]
            # Do not collapse two co-visible objects from one source transitively.
            source_keys = [(entities[key]['robot_id'], entities[key]['session_id']) for key in union]
            if len(set(source_keys)) < len(source_keys):
                link['reason'] = 'same_source_identity_conflict'
                continue
            for key in union:
                groups[key] = union
        self._entity_cache = []
        visited = set()
        self.entity_aliases = {}
        for uid in entities:
            if uid not in self.entity_registry:
                self.entity_registry[uid] = dict(id=identifier('global_entity', uid), order=len(self.entity_registry))
        for uid, group in groups.items():
            if uid in visited:
                continue
            visited.update(group)
            points, _ = voxel_sample(np.vstack([entities[key]['points'] for key in sorted(group)]), size=.07, limit=500)
            canonical = min((self.entity_registry[key] for key in group), key=lambda record: record['order'])['id']
            for key in group:
                original = self.entity_registry[key]['id']
                if original != canonical:
                    self.entity_aliases[original] = canonical
            self._entity_cache.append(dict(id=canonical,
                members=[dict(id=key, robot_id=entities[key]['robot_id'], session_id=entities[key]['session_id'], local_id=entities[key]['local_id']) for key in sorted(group)],
                points=points, aligned=True, objectness='unverified',
                confidence='cross_source_linked_hypothesis' if len(group)>1 else 'source_hypothesis'))

        # Reconstruct from retained *source-local* measurements. No cross-rover
        # pose, graph naming, or simulator object ever informs a local repair.
        self.scene_local_equivalences = []
        if self.config.get('scene_identity_repairs'):
            from collab_floor_equivalence import FloorEquivalenceCache, floor_equivalences
            from collab_furnishing_aliases import FurnishingAliasCache, furnishing_aliases
            frames = [f for f in self.keyframes.values() if self.robots.get(f['robot_id']) == f['source_id']]
            if self.config.get('structural_floor'):
                if self._scene_floor_cache is None:
                    self._scene_floor_cache = FloorEquivalenceCache(self.config['max_keyframes'])
                self.scene_local_equivalences.extend(floor_equivalences(frames, cache=self._scene_floor_cache))
            if self.config.get('compact_part_links'):
                if self._scene_furnishing_cache is None:
                    self._scene_furnishing_cache = FurnishingAliasCache()
                self.scene_local_equivalences.extend(furnishing_aliases(frames, cache=self._scene_furnishing_cache))

    def scene_inputs(self):
        """Cheap source session/confirmation state from THIS solve, not an older UI poll."""
        robots = []
        for r, src in self.robots.items():
            session = self.sessions[src]
            maps = session['submap_ids']
            aligned = bool(maps and self.submaps[maps[-1]]['aligned'])
            robots.append(dict(robot_id=r,session_id=session['session_id'],aligned=aligned,
                               alignment_state='confirmed' if aligned else 'unaligned'))
        return dict(global_entities=self._entity_cache, entity_links=list(self.entity_links.values()),
                    scene_local_equivalences=self.scene_local_equivalences, scene_excluded_links=self.entity_exclusions,
                    shadow_mode=self.config['shadow_mode'], robots=robots)

    def _anchor(self, command):
        robot, reference = str(command['robot_id']), str(command.get('reference_robot_id') or '')
        if not reference and self.reference_session:
            reference = self.sessions[self.reference_session]['robot_id']
        if robot == reference:
            raise ValueError('Anchor source and reference rover must differ')
        relation = valid_transform(command['T_reference_local'])
        source_id, target_id = self.robots.get(robot), self.robots.get(reference)
        if not source_id or not target_id or not self.sessions[source_id]['submap_ids'] or not self.sessions[target_id]['submap_ids']:
            self.pending_anchors = [item for item in self.pending_anchors if item['robot_id'] != robot]
            self.pending_anchors.append(dict(command, reference_robot_id=reference, T_reference_local=relation.tolist()))
            return dict(ok=True, pending=True, reason='Waiting for observations from both rovers')
        a = self.submaps[self.sessions[source_id]['submap_ids'][-1]]
        b = self.submaps[self.sessions[target_id]['submap_ids'][-1]]
        if not b['aligned']:
            raise ValueError('Reference rover must already be aligned to the world')
        for edge in self.constraints.values():
            if edge['kind'] == 'anchor' and edge.get('robot_id') == robot:
                edge.update(active=False, state='replaced')
        edge_id = identifier('anchor', source_id, target_id, self.revision)
        self.constraints[edge_id] = dict(id=edge_id, source=a['id'], target=b['id'],
            T_target_source=np.linalg.inv(b['T_local_submap']) @ relation @ a['T_local_submap'],
            T_reference_local=relation, robot_id=robot, reference_robot_id=reference,
            kind='anchor', state='accepted', active=True, corroborations=0,
            translation_sigma=.02, rotation_sigma=math.radians(1), provenance=str(command.get('provenance', 'operator_supplied_transform')),
            reason=str(command.get('reason', 'Explicit trusted alignment; not automatic recognition')))
        self._event('anchor', f'Trusted alignment: {robot} into {reference}', constraint_id=edge_id)
        return dict(ok=True, constraint_id=edge_id, convention='p_reference_local = T_reference_local @ p_robot_local')

    def _apply_pending_anchors(self):
        pending, self.pending_anchors = self.pending_anchors, []
        for command in pending:
            self._anchor(command)

    def command(self, command):
        action = command.get('action', command.get('type', command.get('command')))
        result = dict(ok=True)
        if action == 'anchor':
            result = self._anchor(command)
        elif action == 'clear_anchor':
            robot = str(command['robot_id'])
            self.pending_anchors = [item for item in self.pending_anchors if item['robot_id'] != robot]
            for edge in self.constraints.values():
                if edge['kind'] == 'anchor' and edge.get('robot_id') == robot:
                    edge.update(active=False, state='rejected')
            self._event('anchor_removed', f'Removed supplied alignment for {robot}; local evidence preserved')
        elif action in ('accept_constraint', 'reject_constraint'):
            edge = self.constraints.get(str(command['id']))
            if edge is None or edge['kind'] == 'odometry':
                raise ValueError('Unknown or non-editable constraint')
            accept = action == 'accept_constraint'
            if accept and edge.get('state') not in ('verified', 'corroborated', 'accepted'):
                raise ValueError('Only geometrically verified constraints can be accepted')
            edge.update(active=accept, state='accepted' if accept else 'rejected', operator_decision=True)
            if edge['id'] in self.candidates:
                self.candidates[edge['id']]['state'] = edge['state']
            if not accept:
                for other in self.constraints.values():
                    if (other.get('active') and not other.get('operator_decision') and
                            edge['id'] in other.get('encounter_witnesses',())):
                        other.update(active=False,state='verified',reason='encounter_witness_rejected')
                        if other['id'] in self.candidates:
                            self.candidates[other['id']].update(state='verified',reason=other['reason'])
            self._event('constraint', f'{action}: evidence remains available', constraint_id=edge['id'])
        elif action in ('accept_entity_link', 'unlink_entities'):
            link = self.entity_links.get(str(command['id']))
            if link is None:
                raise ValueError('Unknown entity association')
            accept = action == 'accept_entity_link'
            if accept and not link.get('alignment_valid'):
                raise ValueError('Entity association requires current verified/supplied alignment')
            link.update(active=accept, state='accepted' if accept else 'rejected', operator_decision=True)
            if accept:
                self.entity_exclusions.discard(link['id'])
            else:
                self.entity_exclusions.add(link['id'])
        elif action == 'set_shadow_mode':
            if type(command.get('enabled')) is not bool:
                raise ValueError('enabled must be a JSON boolean')
            self.config['shadow_mode'] = command['enabled']
            # Changing mode never retroactively accepts historical hypotheses.
            self._event('mode', f"Automatic acceptance {'disabled' if self.config['shadow_mode'] else 'enabled for future corroborated evidence'}")
        elif action not in ('save', 'snapshot'):
            raise ValueError(f'Unknown backend command: {action}')
        if self.match_events is not None:
            self.match_events.operator_command(action)
        self._optimize()
        self._update_entities()
        self.revision += 1
        self._persist_state()
        result['revision'] = self.revision
        return result

    def snapshot(self):
        # Do not run registration on HTTP polls. Only presentation uses these
        # separate poses; solver/identities/persistence still see confirmed data.
        key = (len(self.keyframes), len(self.constraints), tuple(self.robots.values()),
               self.config['shadow_mode'], self.config['provisional_enabled'])
        if self._preview_key != key:
            self._preview_cache = derive_previews(self)
            self._preview_key = key
        audits, preview = self._preview_cache
        robots = []
        for robot_id, source_id in self.robots.items():
            source = self.sessions[source_id]
            maps = [self.submaps[key] for key in source['submap_ids']]
            latest = maps[-1] if maps else None
            latest_frame = self.keyframes[source['keyframe_ids'][-1]] if source['keyframe_ids'] else None
            world_camera = latest['T_world_submap'] @ latest_frame['T_submap_camera'] if latest and latest['aligned'] else None
            robots.append(dict(robot_id=robot_id, session_id=source['session_id'], source_id=source_id,
                frames=source['frames'], keyframes=len(source['keyframe_ids']), submaps=len(maps), status=source['status'],
                aligned=bool(latest and latest['aligned']),
                alignment_state=('confirmed' if latest and latest['aligned'] else
                                 'provisional' if source_id in preview else 'unaligned'),
                last_stamp_ns=source['last_stamp_ns'],
                last_received=source.get('last_received'), pose_quality=source.get('pose_quality'), rejected_poses=source['rejected_poses'],
                evidence=dict(source.get('evidence', {}), retained=len(source['keyframe_ids']),
                              last_retained_stamp_ns=latest_frame['stamp_ns'] if latest_frame else None),
                trajectory=self._trajectory_snapshot(source),
                T_world_camera=world_camera,
                T_world_local=(world_camera @ np.linalg.inv(latest_frame['T_local_camera'])) if world_camera is not None else None))
        maps = []
        per_map = max(32, self.config['snapshot_points']//max(1, len(self.submaps)))
        for submap in self.submaps.values():
            indices = np.linspace(0, len(submap['points'])-1, min(per_map, len(submap['points']))).astype(int)
            maps.append(dict(id=submap['id'], robot_id=submap['robot_id'], session_id=submap['session_id'],
                keyframe_count=len(submap['keyframe_ids']), aligned=submap['aligned'],
                alignment_state=('confirmed' if submap['aligned'] else
                                 'provisional' if submap['source_id'] in preview else 'unaligned'),
                T_preview_world_submap=(preview[submap['source_id']] @ submap['T_local_submap']
                                        if not submap['aligned'] and submap['source_id'] in preview else None),
                T_world_submap=submap['T_world_submap'], T_local_submap=submap['T_local_submap'],
                points=submap['points'][indices], colors=submap['colors'][indices]))
        # The review list is paged to 100 items. Count retained candidates for
        # the current sessions before truncation so the summary explains the run.
        current = set(self.robots.values())
        candidates = [c for c in self.candidates.values() if all(
            self.keyframes.get(c[end], {}).get('source_id') in current for end in ('source', 'target'))]
        checked = [c['verification'] for c in candidates if 'verification' in c]
        failed = [v for v in checked if not v['ok']]
        best = max(failed, key=lambda v: (v.get('visual_inliers', v.get('inliers', 0)),
                                          v.get('depth_correspondences', 0), v.get('visual_matches', 0)), default=None)
        loops = [e for e in self.constraints.values() if e['kind']=='loop'
                 and e.get('source_session') in current and e.get('target_session') in current]
        active = sum(e['active'] for e in loops)
        evidence = dict(retrieved=len(candidates), checked=len(checked), verified=sum(v['ok'] for v in checked),
                        provisional=[r for r in audits if r['status'] == 'provisional'],
                        provisional_diagnostics=audits,
                        active=active, best_rejection=None if best is None else dict(
                            reason=best['reason'], inliers=best.get('visual_inliers', best.get('inliers', 0)),
                            **{k: best[k] for k in ('visual_matches', 'verification_stage', 'matcher') if k in best}))
        if not self.config['shadow_mode']:
            evidence['eligible_loop_count'] = sum(e.get('state') != 'rejected' for e in loops)
            # The newest loop may have been handled by the revision gate, or
            # restored from an older checkpoint. Neither implies a comparison.
            latest = loops[-1] if loops else {}
            check = latest.get('corroboration_check')
            if check and not check.get('shadow_mode') and latest.get('state') != 'rejected':
                evidence['latest_corroboration'] = check
        return plain(dict(schema='crossmaps_collaborative_v1', revision=self.revision, shadow_mode=self.config['shadow_mode'],
            reference_session=self.reference_session, robots=robots, submaps=maps,
            alignment_evidence=evidence, alignment_revision=self._revision_summary(),
            candidates=list(self.candidates.values())[-100:], constraints=list(self.constraints.values()),
            global_entities=self._entity_cache, floor_patch_overlaps=self.floor_patch_overlaps,
            scene_local_equivalences=self.scene_local_equivalences, scene_excluded_links=sorted(self.entity_exclusions),
            entity_links=[{k:v for k,v in link.items() if k not in ('capture_examples','witness_surfaces')} for link in self.entity_links.values()],
            entity_aliases=self.entity_aliases,
            pending_anchors=self.pending_anchors, events=list(self.events),
            stats=dict(keyframes=len(self.keyframes), submaps=len(self.submaps), sessions=len(self.sessions),
                       occluded_parent_shadow={src:t.summary() for src,t in self._occluded_shadows.items()},
                       store_bytes=self.store_bytes, capacity_reason=self.capacity_reason, graph=self.graph_status,
                       limits={name: self.config[name] for name in ('max_keyframes', 'max_submaps', 'max_store_bytes')},
                       evidence_capacity=dict(
                           used=dict(keyframes=len(self.keyframes), submaps=len(self.submaps), store_bytes=self.store_bytes),
                           limits={name: self.config[name] for name in ('max_keyframes', 'max_submaps', 'max_store_bytes')},
                           stationary_bootstrap_keyframes=self.config['stationary_bootstrap_keyframes'],
                           blocked_sources=sum(s.get('status') == 'capacity_reached' for s in self.sessions.values()),
                           counters={name: sum(s.get('evidence', {}).get('counts', {}).get(name, 0) for s in self.sessions.values())
                                     for name in ('retained', 'redundant', 'interval_skipped', 'pose_rejected', 'capacity_reached')}),
                       entity_budgets=dict(native_and_source_masks=self.config['max_entities'],
                           extra_floor=16 if self.config['structural_floor'] else 0,
                           extra_walls=128 if self.config['structural_walls'] else 0,
                           extra_compact=256 if self.config['compact_part_links'] else 0),
                       verification_scheduler=self.verification_schedule.report(),
                       accepted_loops=sum(edge['kind']=='loop' and edge['active'] for edge in self.constraints.values()),
                entity_links=sum(link.get('active', False) and link.get('alignment_valid', False) and link.get('compatible_current', False) for link in self.entity_links.values())),
            semantics=dict(absence_is_negative_evidence=False, automatic_alignment='shadow' if self.config['shadow_mode'] else 'corroborated_only',
                           provisional_display_enabled=self.config['provisional_enabled'] and not self.config['shadow_mode'],
                           provisional_used_for_graph_or_identity=False,
                           local_ids_are_source_owned=True, robot_tf_modified=False, submap_internal_pose_correction=True,
                           geometry_rebuilt_from_original_camera_support=True,
                           T_world_local_is_latest_pose_diagnostic_not_rigid_map_transform=True)))

    @staticmethod
    def _encode_frame(frame):
        metadata = {key: frame[key] for key in ('id', 'source_id', 'submap_id', 'robot_id', 'session_id',
                    'seq', 'stamp_ns', 'rgb_stamp_ns', 'received_monotonic', 'calibration_id', 'feature_space_id', 'pose_quality',
                    'part_mask_pairs','capture_dino_version',camera_archive.STATUS) if key in frame}
        arrays = {key: frame[key] for key in ('rgb', 'depth', 'K', 'T_local_camera', 'points_camera', 'colors')}
        if camera_archive.FIELD in frame:arrays[camera_archive.FIELD]=np.frombuffer(frame[camera_archive.FIELD],np.uint8)
        if frame.get('T_camera_base') is not None:
            arrays['T_camera_base'] = frame['T_camera_base']
        for key in ('global_descriptor', 'geometry_descriptor'):
            arrays[key] = np.asarray(frame[key] if frame[key] is not None else [], dtype=np.float32)
        metadata['surfaces'] = []
        for index, surface in enumerate(frame['surfaces']):
            metadata['surfaces'].append({key: surface[key] for key in ('local_id', 'entity_id', 'quality')})
            if surface.get('observation_support')=='current_mask_depth':
                metadata['surfaces'][-1]['observation_support']='current_mask_depth'
            for key in ('points_camera', 'dino', 'clip'):
                arrays[f's{index}_{key}'] = np.asarray(surface[key] if surface[key] is not None else [], dtype=np.float32)
            if surface.get('capture_dino') is not None:
                arrays[f's{index}_capture_dino'] = surface['capture_dino'].astype(np.float16)
        arrays['metadata'] = np.asarray(json.dumps(plain(metadata), allow_nan=False))
        stream = io.BytesIO()
        np.savez_compressed(stream, **arrays)
        return stream.getvalue()

    def _persist_frame(self, frame, payload):
        if not self.store_dir:
            return
        destination = self.store_dir/f"frame-{frame['id']}.npz"
        temporary = destination.with_suffix('.npz.tmp')
        try:
            with temporary.open('wb') as stream:
                stream.write(payload)
                stream.flush(); os.fsync(stream.fileno())
            os.replace(temporary, destination)
        except BaseException:
            # Only this exact unfinished write is disposable; never remove a
            # committed frame or a prior run's unreferenced evidence.
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                # If cleanup itself fails, retain/account for the partial file.
                self.store_bytes = self._stored_payload_bytes()
            raise

    def _persist_state(self):
        if not self.store_dir:
            return
        state = dict(schema='crossmaps_collaborative_store_v1', revision=self.revision, config=self.config,
            sessions=self.sessions, robots=self.robots, reference_session=self.reference_session,
            submaps={key: {name: value for name, value in item.items() if name not in ('points', 'colors')} for key, item in self.submaps.items()},
            constraints=self.constraints, candidates=self.candidates, entity_links=self.entity_links,
            verification_schedule=dict(checked=sorted(self.verification_schedule.checked),
                                       pending=list(self.verification_schedule.pending.values()),
                                       turn=self.verification_schedule.turn, backfilled=self.verification_schedule.backfilled,
                                       cursor=self.verification_schedule.cursor),
            entity_registry=self.entity_registry,
            alignment_revision_pairs=self._revision_pairs, alignment_revision_history=list(self._revision_history),
            entity_exclusions=sorted(self.entity_exclusions), pending_anchors=self.pending_anchors,
            events=list(self.events), capacity_reason=self.capacity_reason)
        temporary = self.store_dir/'state.json.tmp'
        with temporary.open('w', encoding='utf-8') as stream:
            json.dump(plain(state), stream, allow_nan=False, separators=(',', ':'))
            stream.flush(); os.fsync(stream.fileno())
        os.replace(temporary, self.store_dir/'state.json')

    def _restore(self):
        path = self.store_dir/'state.json'
        if not path.exists():
            return
        state = json.loads(path.read_text(encoding='utf-8'))
        if state.get('schema') != 'crossmaps_collaborative_store_v1':
            raise ValueError('Unsupported collaborative evidence schema')
        self.config = validate_config(dict(state.get('config', {}), **self._overrides))
        for key in ('sessions', 'robots', 'reference_session', 'constraints', 'candidates', 'entity_links', 'pending_anchors', 'capacity_reason', 'revision'):
            setattr(self, key, state[key])
        self.entity_exclusions = set(state.get('entity_exclusions', []))
        self.entity_registry = state.get('entity_registry', {})
        self._revision_pairs = state.get('alignment_revision_pairs', {})
        self._revision_history = deque(state.get('alignment_revision_history', []), maxlen=32)
        self.events = deque(state.get('events', []), maxlen=80)
        self.submaps = state['submaps']
        for submap in self.submaps.values():
            for key in ('T_local_submap', 'T_world_submap'):
                submap[key] = valid_transform(submap[key])
        # Only expected hashed filenames are opened; no pickle/object arrays accepted.
        for source in self.sessions.values():
            for key in source['keyframe_ids']:
                if len(key) != 20 or any(char not in '0123456789abcdef' for char in key):
                    raise ValueError('Invalid persisted frame ID')
                frame_path = self.store_dir/f'frame-{key}.npz'
                with np.load(frame_path, allow_pickle=False) as arrays:
                    frame = json.loads(str(arrays['metadata'].item()))
                    camera_archive.load_archive(frame,arrays)
                    for name in ('rgb', 'depth', 'K', 'T_local_camera', 'points_camera', 'colors'):
                        frame[name] = arrays[name].copy()
                    if 'T_camera_base' in arrays:
                        frame['T_camera_base'] = valid_transform(arrays['T_camera_base'])
                    for name in ('global_descriptor', 'geometry_descriptor'):
                        frame[name] = arrays[name].copy() if arrays[name].size else None
                    available=set(arrays.files) if frame.get('capture_dino_version')==CAPTURE_DINO_VERSION else set()
                    capture_count=0
                    for index, surface in enumerate(frame['surfaces']):
                        for name in ('points_camera', 'dino', 'clip'):
                            data = arrays[f's{index}_{name}']
                            surface[name] = data.copy() if data.size else None
                        name=f's{index}_capture_dino'
                        if name in available and capture_count<MAX_CAPTURE_DINO_SURFACES:
                            cap=capture_descriptor(arrays[name])
                            if cap is not None:
                                surface['capture_dino']=cap
                                capture_count+=1
                self.keyframes[key] = frame
                # A reference session may have no accepted root yet. Even when
                # the graph can't solve, replay must preserve local trajectories.
                frame['T_submap_camera'] = (np.linalg.inv(self.submaps[frame['submap_id']]['T_local_submap'])
                                            @ frame['T_local_camera'])
                self._cache_features(frame)
                self._observe_occlusion_shadow(frame)
                self.store_bytes += frame_path.stat().st_size
            if 'trail' not in source:
                # Old recordings retained only keyframes. Missing sequence
                # numbers can hide rejected poses, so don't invent connections.
                previous = None
                for key in source['keyframe_ids'][-TRAIL_POINTS:]:
                    frame = self.keyframes[key]
                    self._record_trajectory_pose(source, frame, frame, disconnected=(
                        previous is None or frame['seq'] != previous['seq'] + 1))
                    previous = frame
                if previous and (source.get('status') != 'observing' or
                                 source.get('last_seq') != previous['seq']):
                    source['trail']['tracking_lost'] = True
        # Legacy recordings didn't persist rejected pairs once their 300-card
        # review window rolled over. Import every check we *can* prove, and
        # always honor retained loop/operator decisions even off that window.
        saved = state.get('verification_schedule', {})
        checked = [*saved.get('checked', ()),
                   *((c['source'], c['target']) for c in self.candidates.values() if 'verification' in c),
                   *((e['source_frame'], e['target_frame']) for e in self.constraints.values() if e['kind'] == 'loop')]
        schedule = self.verification_schedule
        for left, right in checked:
            if left in self.keyframes and right in self.keyframes:
                schedule.mark(self.keyframes[left], self.keyframes[right])
        schedule.turn = saved.get('turn', 0)
        schedule.backfilled = saved.get('backfilled', 0)
        schedule.cursor = saved.get('cursor', 0)
        for c in saved.get('pending', self.candidates.values()):
            if c.get('state') == 'proposed' and 'verification' not in c:
                schedule.add(c)
        for submap in self.submaps.values():
            self._rebuild_submap(submap)
        self._optimize()
        self._update_entities()
        self._event('restore', 'Restored source evidence and explicit association decisions; no robot TF modified')

    @classmethod
    def replay(cls, store_dir, config=None):
        """Read a stored run into an independent in-memory backend for diagnostics."""
        restored = cls(config=config, store_dir=store_dir)
        restored.store_dir = None
        return restored

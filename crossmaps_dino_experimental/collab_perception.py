"""Shared inference, isolated v2 surface/entity memory for collaborative mapping.

ROS and the heavy model stack are imported lazily. The standalone v2 node is
unchanged unless its external-input constructor is explicitly requested.
Arrays crossing this interface use OpenCV BGR images, RGB point colors and
metres in the calibrated optical-camera frame. No robot TF is published here.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from types import SimpleNamespace

import cv2
import numpy as np
from collab_detail_regions import detail_regions
from collab_part_appearance import CAPTURE_DINO_VERSION, attach_capture_dino
from collab_pose_audit import anchor_comparison, checked_chain
from collab_shared_projection import add_mask_tracks, projection_from_node
from collab_membership import evidence_and_current_owners


MODEL_KEYS = (
    "clip_model_name", "clip_pretrained", "esam_variant", "esam_checkpoint",
    "use_esam_masks", "use_dinov2_features", "dinov2_model_name", "dinov2_repo",
    "dinov2_local_repo", "dinov2_checkpoint", "dinov2_allow_download",
)
FEATURE_KEYS = MODEL_KEYS + (
    "dinov2_input_size", "dinov2_mask_min_weight", "dinov2_context_ring_tokens",
    "dinov2_context_contrast_weight", "clip_mask_embedding_variants", "clip_context_margin_frac",
    "clip_context_bg_alpha", "clip_mask_min_crop_px",
)
SHARED_ATTRIBUTES = (
    "model", "preprocess", "tokenizer", "device", "esam_model",
    "dinov2_model", "dinov2_patch_size", "inference_lock",
)
VIEW_TOPICS = {
    "rgb": "debug/last_observation_rgb", "sam": "esam/mask_overlay",
    "segments": "debug/segment_id_projection", "entities": "debug/entity_id_projection",
    "dino": "dino/feature_view", "dino_similarity": "dino/similarity_view",
    "dino_instances": "dino/instance_view", "clip": "clip/feature_view",
    "clip_similarity": "clip/similarity_view", "depth": "debug/last_observation_depth",
}
VIEW_ALIASES = {"dino_sim": "dino_similarity", "dino_inst": "dino_instances", "clip_sim": "clip_similarity"}


def normalize_descriptor(value):
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    if not value.size or not np.isfinite(value).all():
        return np.zeros(0, dtype=np.float32)
    norm = float(np.linalg.norm(value))
    return value / norm if norm > 1e-8 else np.zeros(0, dtype=np.float32)


def pooled_dino_descriptor(dense):
    """Pool real-image tokens only; letterbox padding is not place evidence."""
    if not dense:
        return np.zeros(0, dtype=np.float32)
    features = np.asarray(dense.get("features", []), dtype=np.float32)
    if features.ndim != 3 or not features.size:
        return np.zeros(0, dtype=np.float32)
    meta = dense.get("meta", {})
    side = int(meta.get("input_size", features.shape[0]))
    run_w, run_h = int(meta.get("resized_w", side)), int(meta.get("resized_h", side))
    off_x, off_y = int(meta.get("offset_x", 0)), int(meta.get("offset_y", 0))
    canvas = np.zeros((side, side), np.float32)
    canvas[off_y:off_y + run_h, off_x:off_x + run_w] = 1.
    weights = cv2.resize(canvas, (features.shape[1], features.shape[0]), interpolation=cv2.INTER_AREA)
    return normalize_descriptor(np.sum(features * weights[..., None], axis=(0, 1)))


def validate_observation(observation):
    """Reject bad input before changing any persistent state or camera output."""
    for key in ("robot_id", "session_id", "seq", "stamp_ns", "calibration_id"):
        if key not in observation:
            raise ValueError(f"Observation missing {key}")
    if not observation["session_id"] or not observation["calibration_id"]:
        raise ValueError("Session and calibration identifiers must be nonempty")
    if int(observation["seq"]) < 0 or int(observation["stamp_ns"]) <= 0:
        raise ValueError("Observation sequence/stamp must be valid")
    rgb = np.asarray(observation["rgb"])
    depth = np.asarray(observation["depth"], dtype=np.float32)
    K = np.asarray(observation["K"], dtype=np.float64).reshape(3, 3)
    preview_only = observation.get("preview_only", False)
    if not isinstance(preview_only, bool):
        raise ValueError("preview_only must be an explicit boolean")
    transform = observation.get("T_local_camera")
    T = None if transform is None and preview_only else np.asarray(transform, dtype=np.float64)
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("rgb must be HxWx3 BGR uint8")
    if depth.shape != rgb.shape[:2]:
        raise ValueError("Depth must already be registered to RGB pixel coordinates")
    if not np.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise ValueError("Invalid camera intrinsics")
    if T is None:
        return rgb, depth, K, T
    if T.shape != (4, 4) or not np.isfinite(T).all():
        raise ValueError("Invalid T_local_camera")
    if (not np.allclose(T[3], [0, 0, 0, 1], atol=1e-6)
            or not np.allclose(T[:3, :3].T @ T[:3, :3], np.eye(3), atol=2e-3)
            or not np.isclose(np.linalg.det(T[:3, :3]), 1., atol=2e-3)):
        raise ValueError("T_local_camera must be a proper rigid transform")
    return rgb, depth, K, T


def depth_points(depth, K, stride=8, min_depth=.2, max_depth=8.):
    vv, uu = np.mgrid[0:depth.shape[0]:stride, 0:depth.shape[1]:stride]
    z = depth[vv, uu]
    good = np.isfinite(z) & (z >= min_depth) & (z <= max_depth)
    uu, vv, z = uu[good], vv[good], z[good]
    points = np.column_stack(((uu - K[0, 2]) * z / K[0, 0],
                              (vv - K[1, 2]) * z / K[1, 1], z)).astype(np.float32)
    return points, uu.astype(np.int32), vv.astype(np.int32)


def _rotation_angle(T):
    return math.degrees(math.acos(float(np.clip((np.trace(T[:3, :3]) - 1.) / 2., -1., 1.))))


class PoseConsistencyGuard:
    """Conservative contradiction detector, NOT odometry or a stationary lock.

    A retained RGB-D anchor makes accumulated yaw drift detectable while the
    scene remains visible. Recovery is bounded registration to that anchor,
    never an unchecked visual-odometry chain or a stationary pose substitute.
    """
    def __init__(self, rotation_deg=5., translation_m=.15, *, enabled=True,
                 max_speed_m_s=2., max_yaw_rate_deg_s=150., rgbd_recovery=True):
        self.rotation_deg = float(rotation_deg)
        self.translation_m = float(translation_m)
        self.enabled = bool(enabled)
        self.max_speed_m_s = float(max_speed_m_s)
        self.max_yaw_rate_deg_s = float(max_yaw_rate_deg_s)
        self.rgbd_recovery = bool(rgbd_recovery)
        self.anchor = None
        self.previous_pose = None
        self.previous_external_pose = None
        self.revalidation_required = False
        self.visual_tracking_active = False
        self.recovery_hits = 0
        self.recovery_candidate = None
        self.session_from_map = None
        self.pending_map_rebase = None
        self.previous_chain = None
        self.orb = cv2.ORB_create(nfeatures=900)

    def _features(self, rgb, depth, K, T):
        scale = min(1., 640. / max(rgb.shape[:2]))
        gray = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY)
        if scale != 1.:
            gray = cv2.resize(gray, None, fx=scale, fy=scale)
        keys, descriptors = self.orb.detectAndCompute(gray, None)
        pixels = np.asarray([k.pt for k in keys], dtype=np.float32).reshape(-1, 2) / scale
        pix = np.rint(pixels).astype(int)
        if len(pix):
            pix[:, 0] = np.clip(pix[:, 0], 0, depth.shape[1] - 1)
            pix[:, 1] = np.clip(pix[:, 1], 0, depth.shape[0] - 1)
        z = depth[pix[:, 1], pix[:, 0]]
        points = np.column_stack(((pixels[:, 0] - K[0, 2]) * z / K[0, 0],
                                  (pixels[:, 1] - K[1, 2]) * z / K[1, 1], z))
        dense, u, v = depth_points(depth, K, max(8, int(math.ceil(max(depth.shape)/64))))
        smooth = cv2.GaussianBlur(gray, (5, 5), 0)
        values = cv2.remap(smooth, (u*scale).astype(np.float32).reshape(-1, 1),
                           (v*scale).astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR).reshape(-1) if len(u) else np.zeros(0)
        return dict(pixels=pixels, descriptors=descriptors, points=points,
                    T=T.copy(), K=K.copy(), shape=depth.shape, dense_points=dense,
                    dense_gray=values, gray=smooth, scale=scale)

    @staticmethod
    def _recovery_evidence(reference, current, matches, ids, visual, depth, K):
        """Independent 3D and dense hold-out checks; PnP count is not enough."""
        evidence = {"recovery_validated": False}
        if (len(ids) < 60 or len(ids)/max(1, len(matches)) < .7
                or len({matches[i].trainIdx for i in ids}) < 60):
            return {**evidence, "recovery_reason": "insufficient_correspondences"}
        a = np.asarray([reference["points"][matches[i].queryIdx] for i in ids])
        b = np.asarray([current["points"][matches[i].trainIdx] for i in ids])
        uv = np.asarray([current["pixels"][matches[i].trainIdx] for i in ids])
        transformed = a @ visual[:3, :3].T + visual[:3, 3]
        errors = np.linalg.norm(transformed-b, axis=1)
        valid = np.isfinite(b).all(axis=1) & (b[:, 2] > .2) & (b[:, 2] < 8.)
        if np.count_nonzero(valid) < 60:
            return {**evidence, "recovery_reason": "insufficient_independent_depth"}
        tolerance = .06 + .02*float(np.median(b[valid, 2]))
        good = valid & (errors < tolerance)
        evidence.update(rgbd_depth_support_fraction=float(np.mean(good)),
                        rgbd_median_error_m=float(np.median(errors[valid])))
        if np.count_nonzero(good) < 60 or np.mean(good) < .75 or np.median(errors[good]) > .045:
            return {**evidence, "recovery_reason": "3d_correspondence_conflict"}
        xyz, pixels = a[good], uv[good]
        extent = np.ptp(pixels, axis=0)/[depth.shape[1], depth.shape[0]]
        bins = np.floor(pixels/[depth.shape[1], depth.shape[0]]*[4, 3]).astype(int)
        cells = len(set(map(tuple, bins)))
        singular = np.linalg.svd(xyz-xyz.mean(axis=0), compute_uv=False)
        ratio = float(singular[-1]/max(1e-8, singular[0]))
        depth_range = float(np.quantile(xyz[:, 2], .9)-np.quantile(xyz[:, 2], .1))
        evidence.update(rgbd_support_cells=cells, rgbd_support_span_fraction=extent.tolist(), rgbd_depth_range_m=depth_range,
                        rgbd_nonplanarity_ratio=ratio)
        if extent[0] < .65 or extent[1] < .4 or cells < 6 or depth_range < .25 or ratio < .02:
            return {**evidence, "recovery_reason": "support_not_distributed_at_multiple_depths"}
        return PoseConsistencyGuard._dense_evidence(reference, current, visual, depth, K, evidence)

    @staticmethod
    def _dense_evidence(reference, current, visual, depth, K, evidence):
        # Validate on a regular depth grid not used by the feature fit. This
        # rejects a moving textured foreground whose background disagrees.
        dense = reference["dense_points"]
        projected = dense @ visual[:3, :3].T + visual[:3, 3]
        positive = projected[:, 2] > .2
        uv_dense = projected[:, :2]/np.maximum(projected[:, 2, None], .01)*[K[0, 0], K[1, 1]]+[K[0, 2], K[1, 2]]
        rounded = np.rint(uv_dense).astype(int)
        inside = positive & (rounded[:, 0] >= 0) & (rounded[:, 0] < depth.shape[1]) & (rounded[:, 1] >= 0) & (rounded[:, 1] < depth.shape[0])
        selected = np.flatnonzero(inside)
        measured = depth[rounded[selected, 1], rounded[selected, 0]]
        good_depth = np.isfinite(measured) & (measured > .2) & (measured < 8.)
        selected, measured = selected[good_depth], measured[good_depth]
        if len(selected) < 200 or len(selected)/max(1, len(dense)) < .6:
            return {**evidence, "recovery_reason": "insufficient_dense_overlap"}
        depth_agrees = np.abs(measured-projected[selected, 2]) < .08+.015*measured
        sampled = cv2.remap(current["gray"], (uv_dense[selected, 0]*current["scale"]).astype(np.float32).reshape(-1, 1),
                            (uv_dense[selected, 1]*current["scale"]).astype(np.float32).reshape(-1, 1), cv2.INTER_LINEAR).reshape(-1)
        difference = sampled.astype(float)-reference["dense_gray"][selected].astype(float)
        difference -= np.median(difference)  # Global exposure offset is not motion.
        photo_agrees = np.abs(difference) < 25.
        joint = float(np.mean(depth_agrees & photo_agrees))
        evidence.update(rgbd_dense_samples=len(selected), rgbd_dense_agreement=joint,
                        rgbd_photometric_median=float(np.median(np.abs(difference))))
        if joint < .70 or np.mean(photo_agrees) < .85:
            return {**evidence, "recovery_reason": "background_or_dense_geometry_conflict"}
        return {**evidence, "recovery_validated": True, "recovery_reason": "distributed_rgbd_and_background_support"}

    def _try_map_rebase(self, reference, current, visual, depth, K, result, proposed_gauge):
        """A map-frame correction is not body motion. Keep the old mapping
        gauge only if continuous wheel odometry, independent visual motion,
        and held-out depth/appearance all support it on two fresh captures.
        This is not global relocalization; earlier absolute drift remains.
        """
        candidate = proposed_gauge @ current['raw_T']
        expected = np.linalg.inv(candidate) @ reference['T']
        jump = np.linalg.inv(current['T']) @ candidate
        dt = (current['stamp_ns']-reference['stamp_ns'])*1e-9
        if (not 0 < dt <= 45. or self.visual_tracking_active
                or _rotation_angle(jump) > 25. or np.linalg.norm(jump[:3,3]) > .65
                or _rotation_angle(expected) > min(35., 1.+self.max_yaw_rate_deg_s*dt)
                or np.linalg.norm(expected[:3,3]) > min(.85, .03+self.max_speed_m_s*dt)):
            result['map_rebase_reason'] = 'outside_bounded_anchor_or_motion_window'
            self.pending_map_rebase = None
            return None
        wheel_test = self.compare(reference['T'], candidate, visual, min(2.,self.rotation_deg), min(.05,self.translation_m))
        result['wheel_visual_error_deg'] = wheel_test['rotation_disagreement_deg']
        result['wheel_visual_error_m'] = wheel_test['translation_disagreement_m']
        if not wheel_test['integration_allowed']:
            result['map_rebase_reason'] = 'wheel_and_rgbd_disagree'
            self.pending_map_rebase = None
            return None
        support = self._dense_evidence(reference, current, expected, depth, K, {})
        if not support['recovery_validated']:
            result['map_rebase_reason'] = support['recovery_reason']
            self.pending_map_rebase = None
            return None
        last = self.pending_map_rebase
        stamp = current['stamp_ns']
        if last is None or (stamp-last[0])*1e-9 > 12. or not self.compare(
                last[1], proposed_gauge, np.eye(4), 1., .05)['integration_allowed']:
            self.pending_map_rebase = (stamp, proposed_gauge.copy())
            return dict(result, status='map_frame_rebase_pending', integration_allowed=False)
        if stamp <= last[0]:
            return dict(result, status='map_frame_rebase_pending', integration_allowed=False)
        self.session_from_map = proposed_gauge
        current['T'] = candidate.copy()
        self.anchor = current
        self.recovery_hits, self.recovery_candidate = 0, None
        self.pending_map_rebase = None
        return dict(result, integration_allowed=True, status='map_frame_rebased',
                    pose_source='map_correction_with_rgbd_and_odom_support',
                    rebase_dense_agreement=support['rgbd_dense_agreement'],
                    rebase_confirmations=2, anchor_stamp_ns=reference['stamp_ns'])

    def _recover(self, reference, current, matches, ids, visual, depth, K, T, stamp_ns, result):
        evidence = self._recovery_evidence(reference, current, matches, ids, visual, depth, K)
        result.update(evidence)
        candidate = reference["T"] @ np.linalg.inv(visual)
        correction = np.linalg.inv(T) @ candidate
        resume_external = (self.visual_tracking_active and result["recovery_validated"]
                           and not result.get("external_pose_discontinuity", False)
                           and _rotation_angle(correction) <= .5
                           and np.linalg.norm(correction[:3, 3]) <= .02)
        # Bounded local registration, not chained VO: preserve the trusted
        # anchor and stop when it is no longer sufficiently observable. A raw
        # pose independently revalidated against this anchor may resume, with
        # the same continuity check below, without starting a corrected chain.
        if not resume_external and (np.linalg.norm(visual[:3, 3]) > .4 or _rotation_angle(visual) > 15.):
            result.update(recovery_validated=False, recovery_reason="outside_trusted_anchor_window")
        if not result["recovery_validated"] or stamp_ns is None:
            self.recovery_hits, self.recovery_candidate = 0, None
            result.update(integration_allowed=False, recovery_confirmations=0)
            return result
        stamp_ns = int(stamp_ns)
        old = self.recovery_candidate
        if old is not None and stamp_ns <= old[0]:
            result.update(integration_allowed=False, recovery_reason="duplicate_recovery_observation",
                          recovery_confirmations=self.recovery_hits)
            return result
        continuous = True
        if old is not None:
            dt = (stamp_ns-old[0])*1e-9
            motion = np.linalg.inv(old[1]) @ candidate
            continuous = (dt <= 30. and np.linalg.norm(motion[:3, 3]) <= .03+self.max_speed_m_s*dt
                          and _rotation_angle(motion) <= 1.+self.max_yaw_rate_deg_s*dt)
        self.recovery_hits = min(3, self.recovery_hits+1) if old is not None and continuous else 1
        self.recovery_candidate = (stamp_ns, candidate)
        result["recovery_confirmations"] = self.recovery_hits
        if self.recovery_hits < 3:
            result.update(integration_allowed=False, status="rgbd_recovery_pending")
            return result
        # Do not switch between a corrected pose and a raw pose merely because
        # raw odometry falls back inside the much looser contradiction gate.
        # Return only after the same independent evidence supports near-equality
        # and the raw source itself has no abrupt discontinuity this frame.
        if resume_external:
            self.visual_tracking_active = False
            self.recovery_hits, self.recovery_candidate = 0, None
            result.update(integration_allowed=True, status="visual_pose_consistent",
                          pose_source="external_tf_rgbd_revalidated", recovery_confirmations=0,
                          resumed_external_pose=True)
            return result
        self.visual_tracking_active = True
        result.update(integration_allowed=True, status="visual_rgbd_recovered",
                      pose_source="validated_rgbd_trusted_anchor", mapping_pose_corrected=True,
                      external_T_local_camera=T.tolist(), corrected_T_local_camera=candidate.tolist(),
                      anchor_stamp_ns=reference.get("stamp_ns"),
                      correction_rotation_deg=_rotation_angle(correction),
                      correction_translation_m=float(np.linalg.norm(correction[:3, 3])))
        return result

    @staticmethod
    def compare(reference_T, current_T, visual_current_reference, rotation_deg=8., translation_m=.25):
        expected = np.linalg.inv(current_T) @ reference_T
        difference = np.linalg.inv(visual_current_reference) @ expected
        rotation, translation = _rotation_angle(difference), float(np.linalg.norm(difference[:3, 3]))
        consistent = rotation <= rotation_deg and translation <= translation_m
        return {"integration_allowed": consistent,
                "status": "visual_pose_consistent" if consistent else "visual_odometry_contradiction",
                "rotation_disagreement_deg": rotation, "translation_disagreement_m": translation,
                "is_localization_fix": False}

    def check(self, rgb, depth, K, T, stamp_ns=None, *, capture_chain=None):
        unvalidated = {"integration_allowed": True, "status": "external_tf_not_validated",
                       "is_localization_fix": False, "guard_enabled": self.enabled,
                       "rgbd_recovery_enabled": self.rgbd_recovery}
        if not self.enabled:
            return unvalidated
        raw_T = T
        if self.session_from_map is not None:
            T = self.session_from_map @ raw_T
        blocked = self.revalidation_required or self.visual_tracking_active
        if blocked:
            unvalidated.update(integration_allowed=False, status="pose_revalidation_required")
        discontinuity = {}
        if stamp_ns is not None and self.previous_external_pose is not None:
            previous_stamp, previous_T = self.previous_external_pose
            dt = (int(stamp_ns) - previous_stamp) * 1e-9
            if dt > 0.:
                delta = np.linalg.inv(previous_T) @ raw_T
                speed = float(np.linalg.norm(delta[:3, 3])) / dt
                rotation_rate = _rotation_angle(delta) / dt
                if speed > self.max_speed_m_s or rotation_rate > self.max_yaw_rate_deg_s:
                    self.revalidation_required = True
                    blocked = True
                    discontinuity = {"external_pose_discontinuity": True, "speed_m_s": speed,
                                     "rotation_rate_deg_s": rotation_rate}
                    unvalidated.update(integration_allowed=False, status="external_pose_discontinuity", **discontinuity)
        if stamp_ns is not None and (self.previous_external_pose is None or int(stamp_ns) > self.previous_external_pose[0]):
            self.previous_external_pose = int(stamp_ns), raw_T.copy()
        current = self._features(rgb, depth, K, T)
        current["stamp_ns"] = None if stamp_ns is None else int(stamp_ns)
        # Keep diagnostic evidence with the actual visual reference. A
        # replacement anchor or a new session must not inherit its predecessor.
        anchor_before = self.anchor
        checked = checked_chain(capture_chain, current['stamp_ns'])
        if checked is not None:
            current['capture_chain'] = checked
        previous_chain = self.previous_chain
        odom_jump = False
        if checked and checked['status'] == 'available':
            if previous_chain and previous_chain['base_frame'] == checked['base_frame']:
                elapsed = (checked['stamp_ns']-previous_chain['stamp_ns'])*1e-9
                body_step = np.linalg.inv(previous_chain['T_odom_base']) @ checked['T_odom_base']
                odom_jump = (elapsed <= 0 or np.linalg.norm(body_step[:3,3]) > .03+self.max_speed_m_s*elapsed
                             or _rotation_angle(body_step) > 1.+self.max_yaw_rate_deg_s*elapsed)
            if not previous_chain or previous_chain['stamp_ns'] < checked['stamp_ns']:
                self.previous_chain = checked
        current['raw_T'] = raw_T
        proposed_gauge = None
        ref_chain = anchor_before.get('capture_chain') if anchor_before is not None else None
        if (ref_chain and checked and ref_chain['status'] == checked['status'] == 'available'
                and ref_chain['base_frame'] == checked['base_frame']
                and ref_chain['stamp_ns'] < checked['stamp_ns']):
            # Express this observation through the anchor's map←odom link
            # rather than today's map←odom. Evaluate the step at the *rover*,
            # not at a potentially distant odometry origin.
            gauge = (anchor_before['T'] @ np.linalg.inv(anchor_before['raw_T']) @
                     ref_chain['T_map_odom'] @ np.linalg.inv(checked['T_map_odom']))
            change = np.linalg.inv(T) @ gauge @ raw_T
            if _rotation_angle(change) > self.rotation_deg or np.linalg.norm(change[:3,3]) > self.translation_m:
                proposed_gauge = gauge
        if self.session_from_map is not None and (proposed_gauge is not None or
                                                  not checked or checked['status'] != 'available'):
            # After rebasing, lost overlap cannot silently let a *second*
            # correction through. Before any rebase, an ordinary scan update
            # after turning out of view is not a visual contradiction.
            blocked = self.revalidation_required = True
            unvalidated.update(integration_allowed=False, status="pose_revalidation_required")
        def accepted(value):
            if 'capture_chain' in current:
                diagnostic = dict(current['capture_chain'])
                if anchor_before is not None:
                    diagnostic['visual_anchor_stamp_ns'] = anchor_before.get('stamp_ns')
                    diagnostic['anchor_delta'] = anchor_comparison(anchor_before.get('capture_chain'), diagnostic)
                value['capture_chain'] = diagnostic
            value["rgbd_recovery_active"] = self.visual_tracking_active
            value.setdefault("recovery_confirmations", self.recovery_hits)
            if self.session_from_map is not None and value['integration_allowed']:
                if not value.get('mapping_pose_corrected'):
                    value['corrected_T_local_camera'] = (self.session_from_map @ raw_T).tolist()
                value.update(mapping_pose_corrected=True, external_T_local_camera=raw_T.tolist(),
                             session_map_gauge_applied=True)
                value.setdefault('pose_source', 'capture_time_map_in_continuous_session_frame')
            if stamp_ns is not None and value["integration_allowed"]:
                pose = np.asarray(value["corrected_T_local_camera"]) if value.get("mapping_pose_corrected") else T
                self.previous_pose = int(stamp_ns), pose.copy()
            return value
        def unknown():
            # A weak intervening frame cannot contribute to three consecutive
            # independent confirmations or release a previously latched guard.
            self.recovery_hits, self.recovery_candidate = 0, None
            self.pending_map_rebase = None
            return accepted(unvalidated)
        # Once a rebase exists, it is unsafe to apply a cached change of
        # coordinates to an unaudited map frame, even if loose single-frame
        # PnP would pass. Likewise simultaneous fast odometry motion and a
        # map shift can cancel out in raw map←camera. Do not let either case
        # fall through to the ordinary PnP acceptance path on this capture.
        missing_chain = (not checked or checked['status'] != 'available' or
                         (self.session_from_map is not None and
                          (not ref_chain or ref_chain['status'] != 'available' or
                           ref_chain['base_frame'] != checked['base_frame'])))
        if ((self.session_from_map is not None and missing_chain) or odom_jump):
            self.revalidation_required = True
            unvalidated.update(integration_allowed=False, status='pose_revalidation_required',
                               revalidation_reason=('odom_body_discontinuity' if odom_jump
                                                    else 'rebased_map_chain_unavailable'))
            return unknown()
        if self.anchor is None:
            self.anchor = current
            return accepted(unvalidated)
        reference = self.anchor
        if reference["descriptors"] is None:
            if not blocked:
                self.anchor = current
            return unknown()
        if current["descriptors"] is None:
            return unknown()
        if reference["shape"] != current["shape"] or not np.allclose(reference["K"], K):
            if not blocked:
                self.anchor = current
            return unknown()
        matches = cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(reference["descriptors"], current["descriptors"], k=2)
        matches = [pair[0] for pair in matches if len(pair) == 2 and pair[0].distance < .72 * pair[1].distance]
        matches = [m for m in matches if np.isfinite(reference["points"][m.queryIdx]).all()
                   and .2 < reference["points"][m.queryIdx, 2] < 8.]
        if len(matches) < 24:
            # A changed viewpoint can require a new anchor. Do not reset merely
            # because a valid stationary contradiction has been observed.
            if not blocked:
                self.anchor = current
            return unknown()
        xyz = np.asarray([reference["points"][m.queryIdx] for m in matches], np.float64)
        uv = np.asarray([current["pixels"][m.trainIdx] for m in matches], np.float64)
        try:
            ok, rvec, tvec, inliers = cv2.solvePnPRansac(xyz, uv, K, None, iterationsCount=150,
                    reprojectionError=2.5, confidence=.995, flags=cv2.SOLVEPNP_EPNP)
        except cv2.error:
            return unknown()
        if not ok or inliers is None or len(inliers) < 24 or len(inliers) / len(matches) < .55:
            return unknown()
        ids = inliers.reshape(-1)
        spread = np.ptp(uv[ids], axis=0) / np.array([depth.shape[1], depth.shape[0]])
        if np.any(spread < .25):
            return unknown()
        visual = np.eye(4)
        visual[:3, :3] = cv2.Rodrigues(rvec)[0]
        visual[:3, 3] = tvec.reshape(3)
        transformed = xyz[ids] @ visual[:3, :3].T + visual[:3, 3]
        rounded = np.rint(uv[ids]).astype(int)
        measured = depth[rounded[:, 1], rounded[:, 0]]
        good = np.isfinite(measured) & (measured > .2)
        if np.count_nonzero(good) < 16 or np.median(np.abs(transformed[good, 2] - measured[good])) > .08:
            return unknown()
        result = self.compare(reference["T"], T, visual, self.rotation_deg, self.translation_m)
        result["visual_inliers"] = len(ids)
        result["visual_matches"] = len(matches)
        result["visual_unique_inlier_targets"] = len({matches[i].trainIdx for i in ids})
        result["guard_enabled"] = True
        result["rgbd_recovery_enabled"] = self.rgbd_recovery
        if discontinuity:
            result.update(discontinuity, integration_allowed=False, status="external_pose_discontinuity")
        # A second map correction can be canceled by equally large *plausibly
        # slow* slip in wheel odometry: raw map pose and PnP then agree despite
        # disagreeing with the old trusted wheel frame. Don't propagate the
        # old gauge into this new map or change it without fresh evidence.
        needs_new_gauge = self.session_from_map is not None and proposed_gauge is not None
        if not result["integration_allowed"] or self.visual_tracking_active or needs_new_gauge:
            if proposed_gauge is not None and self.rgbd_recovery and not odom_jump:
                rebase = self._try_map_rebase(reference, current, visual, depth, K, result, proposed_gauge)
                if rebase is not None:
                    self.revalidation_required = not rebase['integration_allowed']
                    return accepted(rebase)
            else:
                self.pending_map_rebase = None
            if needs_new_gauge:
                self.revalidation_required = True
                self.recovery_hits, self.recovery_candidate = 0, None
                result.update(integration_allowed=False, status='pose_revalidation_required',
                              revalidation_reason='new_map_correction_not_supported')
                return accepted(result)
            if self.rgbd_recovery:
                result = self._recover(reference, current, matches, ids, visual, depth, K, T, stamp_ns, result)
            else:
                result.update(integration_allowed=False)
        else:
            self.recovery_hits, self.recovery_candidate = 0, None
            self.pending_map_rebase = None
        self.revalidation_required = not result["integration_allowed"]
        if (result["integration_allowed"] and not self.visual_tracking_active
                and (np.linalg.norm(visual[:3, 3]) > .4 or _rotation_angle(visual) > 15.)):
            self.anchor = current
        return accepted(result)


def _make_node(robot_id, parameters, shared_models, context, image_sink):
    """Import ROS only when a real rover observation actually needs inference."""
    from rclpy.parameter import Parameter
    from crossmaps_v2_node import CrossMapsNode

    class FleetNode(CrossMapsNode):
        def create_publisher(self, msg_type, topic, qos_profile, **kwargs):
            if topic.startswith("/crossmaps/"):
                topic = f"/crossmaps/robots/{robot_id}/" + topic[len("/crossmaps/"):]
            return super().create_publisher(msg_type, topic, qos_profile, **kwargs)

        def debug_rgb_image_has_subscribers(self, raw_pub, compressed_pub):
            return True  # HTTP camera consumers do not appear in ROS discovery.

        def publish_debug_rgb_image(self, raw_pub, compressed_pub, rgb_img, header_msg, compressed_format="jpeg"):
            suffix = raw_pub.topic_name.split(f"/crossmaps/robots/{robot_id}/", 1)[-1]
            view = next((v for v, topic in VIEW_TOPICS.items() if topic == suffix), None)
            if view:
                stamp = header_msg.stamp
                image_sink(robot_id, view, cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR),
                           int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec))
            return super().publish_debug_rgb_image(raw_pub, compressed_pub, rgb_img, header_msg, compressed_format)

        def lookup_T_publish_internal(self, stamp_msg=None):
            return np.eye(4, dtype=np.float32)

    return FleetNode(node_name=f"crossmaps_collaborative_{robot_id}", context=context,
                     parameter_overrides=[Parameter(name, value=value) for name, value in parameters.items()],
                     external_inputs=True, shared_models=shared_models)


class PerceptionFleet:
    """Serialized perception work; image/health snapshots are HTTP-thread safe.

    Optional ``node_factory`` provides a lightweight seam for deterministic
    tests, not a different production perception implementation.
    """
    def __init__(self, config, context=None, node_factory=None):
        self.config, self.context = config, context
        self.node_factory = node_factory or _make_node
        self.robots = {str(item["id"]): item for item in config.get("robots", [])}
        if not self.robots or len(self.robots) != len(config.get("robots", [])):
            raise ValueError("At least one uniquely named rover is required")
        if any(not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]*", robot) for robot in self.robots):
            raise ValueError("Rover IDs must be valid ROS name components")
        self._parameters = {}
        self._pose_config = dict(config.get("pose_guard", {}))
        base = dict(config.get("perception", {}).get("parameters", {}))
        model_signature = None
        for robot, settings in self.robots.items():
            params = {**base, **settings.get("parameters", {})}
            if str(params.get("segment_frame_assignment_mode", "fine_image")).lower() in ("", "off", "false", "legacy", "per_mask"):
                raise ValueError("Collaborative observation export requires fine-image segment assignment")
            signature = {key: params.get(key) for key in MODEL_KEYS}
            if model_signature is not None and signature != model_signature:
                raise ValueError("All rovers must use the same shared model configuration")
            model_signature = signature
            params.update(use_async_semantic_worker=False, autoload_map_state=False, autosave_map_state=False,
                          stationary_pose_lock=False, use_ray_consistency=False, use_clip_dense_features=False,
                          internal_frame=f"{robot}/local", publish_frame=f"{robot}/local", world_model_source_id=robot)
            self._parameters[robot] = params
        self._nodes, self._sessions, self._last, self._guards = {}, {}, {}, {}
        self._mask_tracks = {}
        self._floor_tracks = {}
        self._wall_tracks = {}
        self._compact_tracks = {}
        self._last_integrated, self._preview_cache, self._active_frames = {}, {}, {}
        self._models = None
        self._images, self._health, self._shared_projections = {}, {}, {}
        self._recovery_frames,self._recovery_jpegs,self._recovery_nodes={},{},{}
        self._recovery_errors={}
        self._snapshot_lock = threading.Lock()
        self._process_lock = threading.Lock()

    @property
    def nodes(self):
        return tuple(self._nodes.values())

    def _put_image(self, robot, view, bgr, stamp):
        ok, data = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
        if ok:
            with self._snapshot_lock:
                frame = self._active_frames.get(robot, {})
                self._images[(robot, view)] = (data.tobytes(), int(stamp),
                    frame.get("session_id", self._sessions.get(robot)),
                    frame.get("received_monotonic", time.monotonic()))

    def get_image(self, robot, view, session_id=None):
        with self._snapshot_lock:
            image = self._images.get((str(robot), VIEW_ALIASES.get(view, view)))
            return image[:2] if image is not None and (session_id is None or image[2] == session_id) else None

    def image_with_receipt(self, robot, view, session_id):
        """Bytes and input receipt time from the same stored observation."""
        with self._snapshot_lock:
            image = self._images.get((str(robot), VIEW_ALIASES.get(view, view)))
            return (image[0], image[3]) if image is not None and image[2] == session_id else None

    def image_metadata(self, robot, session_id=None):
        """Acquisition monotonic times, independent of transient worker health."""
        with self._snapshot_lock:
            ages = {view: image[3] for (source, view), image in self._images.items()
                    if source == str(robot) and (session_id is None or image[2] == session_id)}
            projection=self._shared_projections.get(str(robot))
            if projection is not None and (session_id is None or projection.session_id==session_id):
                ages['shared_entity']=projection.received_monotonic
            local=self._recovery_frames.get(str(robot))
            if local and (session_id is None or local.session_id==session_id):
                ages['local_objects']=local.received_monotonic
            return ages

    def recovery_image(self,robot,session_id):
        """Only live measured local objects, never shared identity votes or old sessions."""
        with self._snapshot_lock:
            frame=self._recovery_frames.get(robot)
            if frame is None or frame.session_id!=session_id:return None
            cached=self._recovery_jpegs.get(robot)
            if cached and cached[0] is frame:return cached[1],frame.received_monotonic
        try:
            from collab_shared_projection import render_recovered_camera
            jpeg=render_recovered_camera(frame)
        except Exception as exc:
            with self._snapshot_lock:
                # A reader finishing late cannot invalidate a newer capture.
                if self._recovery_frames.get(robot) is frame:
                    self._invalidate_recovery_locked(robot,session_id,'encode',exc)
            return None
        with self._snapshot_lock:
            current=self._recovery_frames.get(robot)
            if current is None or current.session_id!=session_id:return None
            if current is frame:self._recovery_jpegs[robot]=(frame,jpeg)
        return jpeg,frame.received_monotonic

    def recovery_nodes(self,robot,session_id,min_receipt=0.):
        from copy import deepcopy
        with self._snapshot_lock:
            frame=self._recovery_frames.get(robot)
            if frame is None or frame.session_id!=session_id or frame.received_monotonic<min_receipt:return None
            return deepcopy(self._recovery_nodes.get(robot))

    def shared_projection(self, robot, session_id):
        """Immutable source raster from the last successful local integration."""
        with self._snapshot_lock:
            p=self._shared_projections.get(str(robot))
            return p if p is not None and p.session_id==session_id else None

    def health(self):
        with self._snapshot_lock:
            result={robot: dict(data) for robot, data in self._health.items()}
            for robot,(session,error) in self._recovery_errors.items():
                if robot in result and result[robot].get('session_id')==session:
                    result[robot]['local_object_recovery']=dict(error)
            return result

    def _invalidate_recovery_locked(self,robot,session,stage,exc):
        self._recovery_frames.pop(robot,None)
        self._recovery_nodes.pop(robot,None)
        self._recovery_jpegs.pop(robot,None)
        # A single bounded status per source; no frame-by-frame log or exception text.
        self._recovery_errors[robot]=(session,{'status':'unavailable','stage':stage,
                                               'error_type':type(exc).__name__})

    def _update_recovery(self,node,robot,session,*,projection=None,depth=None,K=None,
                         T=None,bgr=None,stamp=None,masks=(),observation=None):
        """Best effort, after native projection & packet construction. No native writes."""
        if getattr(node,'_recovery_disabled',False):
            return
        state=getattr(node,'_object_recovery',None)
        arb=getattr(node,'_part_arbitrator',None)
        stage='reset'
        try:
            with self._snapshot_lock:
                failed=self._recovery_errors.get(robot)
            # Only the producer thread resets the tracker, including after an
            # asynchronous camera encoder failure. Keep the track ID high-water mark.
            if projection is None or (failed and failed[0]==session and failed[1]['stage']=='encode'):
                if state is not None:
                    state.reset_continuity()
                    node._recovery_observations=None
                if arb is not None:arb.reset_continuity()
                if projection is None:
                    if arb is not None:
                        with self._snapshot_lock:
                            self._recovery_frames.pop(robot,None)
                            self._recovery_nodes.pop(robot,None)
                            self._recovery_jpegs.pop(robot,None)
                    return
            stage='prepare'
            from collab_object_recovery import ObjectRecovery
            from collab_recovery_observations import RecoveryObservations
            from collab_shared_projection import projection_step,recovered_camera_frame
            if state is None:
                state=node._object_recovery=ObjectRecovery()
            if getattr(node,'_recovery_observations',None) is None:
                node._recovery_observations=RecoveryObservations()
            base=projection_step(depth.shape)
            stride=max(1,int(np.ceil(max(projection.owners.shape[1]/240,projection.owners.shape[0]/144))))
            step=base*stride
            owners=projection.owners[::stride,::stride]
            stage='observe'
            params=dict(stamp=stamp,depth=depth,K=K,pose=T,bgr=bgr,
                owners=owners,local_ids=projection.local_ids,
                masks=[m[::step,::step] for m in masks[:96] if isinstance(m,np.ndarray) and m.shape==depth.shape],
                step=step,calibration=observation['calibration_id'])
            pred,labels=state.observe(**params)
            stage='project'
            local=recovered_camera_frame(projection,pred,labels,depth,base,stride)
            stage='hypotheses'
            nodes=node._recovery_observations.update(robot,session,stamp,state,
                owners,pred,labels,depth,K,T,step)
            if self.config['perception'].get('arbitrate_local_parts',False):
                stage='arbitrate'
                from copy import deepcopy
                from collab_competing_names import RevisableParts
                from collab_shared_projection import arbitrated_measured_frame
                if self.config['input'].get('use_sim_time') is not True:
                    raise ValueError('Arbitration is available only in the simulation preview')
                if arb is None:arb=node._part_arbitrator=RevisableParts()
                revised,rlabels=arb.observe(**params,base_owners=pred,base_ids=labels)
                if arb._stamp!=stamp:raise ValueError('No fresh arbitration observation')
                local=arbitrated_measured_frame(local,pred,revised,rlabels,depth,base,stride)
                # Only expose decisions, not the pre-arbitration fragment tracker's
                # candidate "confirmed" nodes. The existing recovered node list
                # above continues to describe C; no entry in it is a shared ID.
                nodes['part_arbitration']=dict(scope='capture_local_measurements_only',
                    source_key=[str(robot),str(session)],capture_stamp_ns=int(stamp),
                    observed_sites=int(arb.diagnostics.get('changed_sites',0)),
                    reviewed_components=int(arb.diagnostics.get('arbitrated_components',0)),
                    events=deepcopy(arb._arbitrations))
            with self._snapshot_lock:
                self._recovery_frames[robot]=local
                self._recovery_nodes[robot]=nodes
                self._recovery_jpegs.pop(robot,None)
                self._recovery_errors.pop(robot,None)
        except Exception as exc:
            if state is not None and stage!='reset':
                try:
                    state.reset_continuity()
                    if arb is not None:arb.reset_continuity()
                except Exception as reset_error:
                    stage,exc='reset',reset_error
            if stage=='reset':
                # Never replace a broken state with an ID counter starting at zero.
                # A fresh native session gets a new node and can use recovery again.
                node._recovery_disabled=True
            node._recovery_observations=None
            with self._snapshot_lock:
                self._invalidate_recovery_locked(robot,session,stage,exc)

    def _get_node(self, robot, session):
        if self._sessions.get(robot) != session:
            old = self._nodes.pop(robot, None)
            if old is not None:
                old.destroy_node()
            self._last.pop(robot, None)
            self._last_integrated.pop(robot, None)
            self._preview_cache.pop(robot, None)
            self._active_frames.pop(robot, None)
            self._mask_tracks.pop(robot, None)
            self._floor_tracks.pop(robot, None)
            self._wall_tracks.pop(robot, None)
            self._compact_tracks.pop(robot, None)
            guard = self._pose_config
            self._guards[robot] = PoseConsistencyGuard(
                enabled=guard.get("enabled", True),
                rotation_deg=guard.get("max_rotation_error_deg", 5.),
                translation_m=guard.get("max_translation_error_m", .15),
                max_speed_m_s=guard.get("max_speed_m_s", 2.),
                max_yaw_rate_deg_s=guard.get("max_yaw_rate_deg_s", 150.),
                rgbd_recovery=guard.get("rgbd_recovery", True))
            with self._snapshot_lock:
                self._images = {key: val for key, val in self._images.items() if key[0] != robot}
                self._shared_projections.pop(robot,None)
                self._recovery_frames.pop(robot,None)
                self._recovery_jpegs.pop(robot,None)
                self._recovery_nodes.pop(robot,None)
                self._recovery_errors.pop(robot,None)
            node = self.node_factory(robot, self._parameters[robot], self._models, self.context, self._put_image)
            self._nodes[robot] = node
            self._sessions[robot] = session
            if self._models is None:
                self._models = {name: getattr(node, name) for name in SHARED_ATTRIBUTES}
        return self._nodes[robot]

    @staticmethod
    def _header(stamp_ns, frame_id):
        try:
            from std_msgs.msg import Header
            msg = Header()
        except ImportError:
            msg = SimpleNamespace(stamp=SimpleNamespace())
        msg.stamp.sec, msg.stamp.nanosec = divmod(int(stamp_ns), 1_000_000_000)
        msg.frame_id = frame_id
        return msg

    def process(self, observation):
        with self._process_lock:
            try:
                return self._process(observation)
            except Exception as error:
                robot = str(observation.get("robot_id", "unknown"))
                with self._snapshot_lock:
                    previous = self._health.get(robot, {})
                    self._health[robot] = {**previous, "status": "error", "error": str(error)}
                raise

    def _process(self, observation):
        bgr, depth, K, T = validate_observation(observation)
        robot, session = str(observation["robot_id"]), str(observation["session_id"])
        if robot not in self.robots:
            raise ValueError(f"Unknown rover {robot}")
        seq, stamp = int(observation["seq"]), int(observation["stamp_ns"])
        preview_only = observation.get("preview_only", False)
        previous = self._last.get(robot) if self._sessions.get(robot) == session else None
        promoting = bool(previous and stamp == previous[1] and previous[2] and not preview_only)
        if previous and (seq <= previous[0] or stamp < previous[1] or (stamp == previous[1] and not promoting)):
            raise ValueError("Duplicate or out-of-order observation; not independent evidence")
        started = time.perf_counter()
        def stage(name):
            with self._snapshot_lock:
                self._health[robot] = {"seq": seq, "stamp_ns": stamp, "session_id": session,
                                      "status": "processing", "stage": name}
        stage("loading_models" if robot not in self._nodes else "pose_validation")
        node = self._get_node(robot, session)
        received = float(observation.get("received_monotonic", time.monotonic()))
        if not math.isfinite(received):
            received = time.monotonic()
        rgb_stamp = int(observation.get("rgb_stamp_ns", stamp))
        signature = (session, stamp, rgb_stamp, observation["calibration_id"])
        cached = self._preview_cache.get(robot) if promoting else None
        reused = bool(cached is not None and cached["signature"] == signature
                      and np.array_equal(cached["rgb"], bgr)
                      and np.array_equal(cached["depth"], depth, equal_nan=True)
                      and np.array_equal(cached["K"], K))
        if reused:
            received = cached["received_monotonic"]
        with self._snapshot_lock:
            self._active_frames[robot] = dict(session_id=session, received_monotonic=received)
        # Camera-space previews never depend on pose validity or map fusion.
        self._put_image(robot, "rgb", bgr, rgb_stamp)
        valid = np.isfinite(depth) & (depth > 0.)
        depth_u8 = np.clip(255. * (1. - np.where(valid, depth, 8.) / 8.), 0, 255).astype(np.uint8)
        depth_color = cv2.applyColorMap(depth_u8, cv2.COLORMAP_TURBO)
        depth_color[~valid] = 0
        self._put_image(robot, "depth", depth_color, stamp)
        value = lambda key: node.get_parameter(key).value
        if node.model is None:
            raise RuntimeError("Shared CLIP model is unavailable; semantic integration is disabled")
        if bool(value("use_esam_masks")) and node.esam_model is None:
            raise RuntimeError("eSAM model failed to load; verify esam_checkpoint and the EfficientSAM installation")
        if bool(value("use_dinov2_features")) and node.dinov2_model is None:
            raise RuntimeError("DINO model failed to load; verify its local repository/checkpoint or download configuration")
        stage("pose_validation")
        if preview_only:
            provided = observation.get("pose_quality")
            pose = dict(provided) if isinstance(provided, dict) else {"status": provided or "timestamped_tf_unavailable"}
            pose.update(integration_allowed=False, is_localization_fix=False, guard_evaluated=False)
        else:
            pose = self._guards[robot].check(bgr, depth, K, T, stamp,
                                             capture_chain=observation.get('capture_chain'))
            pose["guard_evaluated"] = True
        if pose["integration_allowed"] and pose.get("mapping_pose_corrected"):
            # This is a validated camera-to-local transform, never a change to
            # robot TF. Preserve the raw source matrix in pose_quality; backend
            # keyframes and local surface fusion must use the exact same pose.
            T = np.asarray(pose["corrected_T_local_camera"], dtype=np.float64)
        result = {**observation, "T_local_camera": T,
                  "integration_allowed": pose["integration_allowed"], "pose_quality": pose}
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        points, uu, vv = depth_points(depth, K, max(1, int(value("stride"))),
                                     float(value("min_depth_m")), float(value("max_depth_m")))
        if not len(points) and pose["integration_allowed"]:
            raise ValueError("No valid depth support; no semantic map update performed")
        node.fx, node.fy, node.cx, node.cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        header = self._header(stamp, f"{robot}/camera_optical")
        rgb_header = self._header(rgb_stamp, f"{robot}/camera_optical")
        phases = dict(sam_ms=0., dino_ms=0., pool_clip_ms=0., fusion_ms=0.)
        if reused:
            masks, scores, dense, dino, quality, clip = cached["features"]
            detail_count = cached.get("detail_count", 0)
        else:
            stage("eSAM")
            mark = time.perf_counter()
            masks, scores = node.segment_esam_masks(rgb)
            phases["sam_ms"] = (time.perf_counter() - mark) * 1000
            mark = time.perf_counter()
            extra, priors = detail_regions(bgr, depth, masks, self.config.get('perception', {}).get('rgbd_detail_regions', 0),
                                          min_depth=float(value('min_depth_m')), max_depth=float(value('max_depth_m')))
            detail_count = len(extra)
            if extra:
                masks = [*masks, *extra]
                scores = np.concatenate((scores, np.asarray(priors,np.float32)))
            phases["rgbd_proposals_ms"] = (time.perf_counter() - mark) * 1000
            stage("DINO")
            mark = time.perf_counter()
            dense = node.compute_dinov2_dense_features(rgb)
            phases["dino_ms"] = (time.perf_counter() - mark) * 1000
            stage("CLIP_and_pooling")
            mark = time.perf_counter()
            if masks:
                dino, quality = node.compute_dinov2_mask_embeddings(masks, dense, return_quality=True)
                clip = node.compute_mask_embeddings_batched(rgb, masks, dense_clip=None)
            else:
                dino, quality, clip = np.zeros((0, 0), np.float32), np.zeros(0, np.float32), np.zeros((0, 0), np.float32)
            phases["pool_clip_ms"] = (time.perf_counter() - mark) * 1000
        surfaces, part_mask_pairs, track_overlays, footprint_overlays = [], [], [], []
        if pose["integration_allowed"]:
            point_local = (points @ T[:3, :3].T + T[:3, 3]).astype(np.float32)
            semantic = dict(seq=seq, obs_time_s=node.now_sec(), rgb_cv=rgb, rgb_header=rgb_header, depth_header=header,
                            pts_int=point_local, cam_int=T[:3, 3].astype(np.float32), uu=uu, vv=vv,
                            z_cam=points[:, 2], image_shape=depth.shape, masks=masks, mask_scores=scores,
                            mask_emb=clip, dino_mask_emb=dino, dino_mask_quality=quality,
                            dense_clip=None, dense_dino=dense)
            mark = time.perf_counter()
            stage("local_fusion_and_identity")
            previous_projection = getattr(node, 'last_segment_projection_context', None)
            warp=None
            warp_params=self.config.get('perception',{})
            use_footprint=warp_params.get('compact_warp_footprint',False)
            if use_footprint and warp_params.get('compact_warp_birth',False):
                raise ValueError('Scoped footprint cannot be combined with whole-segment compact births')
            if warp_params.get('preassignment_depth_warp',False) or warp_params.get('compact_warp_birth',False) or use_footprint:
                from collab_preassignment_warp import PreassignmentWarp
                warp=getattr(node,'_preassignment_warp',None)
                if warp is None:
                    warp=PreassignmentWarp(max_gap_s=warp_params.get('preassignment_warp_gap_s',1.25),
                                           disjoint_birth_veto=warp_params.get('compact_birth_disjoint_veto',True))
                    node._preassignment_warp=warp  # node is unique to this rover and session
                warp.begin(depth,K,T,stamp,observation['calibration_id'])
                if warp_params.get('preassignment_depth_warp',False):semantic['preassignment_warp']=warp
                if warp_params.get('compact_warp_birth',False):semantic['compact_warp_birth']=warp
            boundary_guard=None
            if self.config.get('perception',{}).get('local_surface_boundaries',False):
                from collab_surface_boundaries import CaptureBoundaryGuard
                boundary_guard=CaptureBoundaryGuard(bgr,depth,K,points,uu,vv)
                semantic['local_boundary_guard']=boundary_guard
            if not node.apply_semantic_result(semantic, "collaborative"):
                raise ValueError("Local perception rejected this observation")
            if warp is not None:
                warp.commit(uu,vv,getattr(node,'last_observation_point_segments',()))
                result['preassignment_warp']=dict(warp.counts)
            phases["fusion_ms"] = (time.perf_counter() - mark) * 1000
            self._last_integrated[robot] = stamp
            surfaces, part_mask_pairs = self._surface_evidence(node, points, dino, quality, masks, uu, vv,
                record_parts=self.config.get('perception', {}).get('record_part_mask_pairs', False))
            if self.config.get('perception',{}).get('source_mask_tracks',False):
                from collab_mask_tracks import SourceMaskTracks
                if robot not in self._mask_tracks: self._mask_tracks[robot]=SourceMaskTracks()
                dim=int(getattr(node,"dino_base_dim",0)) or None
                patches, track_overlays = self._mask_tracks[robot].observe(
                    stamp_ns=stamp,bgr=bgr,depth=depth,K=K,T_local_camera=T,masks=masks,
                    dino=dino[:,:dim],clip=clip,quality=quality,existing_surfaces=surfaces)
                surfaces.extend(patches)
            if self.config.get('backend',{}).get('compact_part_links',False):
                from collab_compact_parts import CompactPartTracks
                if robot not in self._compact_tracks:
                    if self.config.get('perception',{}).get('compact_reacquisition',False):
                        from collab_patch_reacquisition import ReacquiringCompactPartTracks
                        self._compact_tracks[robot]=ReacquiringCompactPartTracks()
                    else:
                        self._compact_tracks[robot]=CompactPartTracks()
                compact, extra_overlays=self._compact_tracks[robot].observe(stamp_ns=stamp,bgr=bgr,depth=depth,
                    K=K,T_local_camera=T,dense=dense,existing_surfaces=surfaces)
                for row in compact:row.pop('capture_dino',None)  # dino is already this capture's patch descriptor
                surfaces.extend(compact)
                track_overlays.extend(extra_overlays)
            if self.config.get('backend',{}).get('structural_floor',False):
                from collab_floor_tracks import SourceFloorTracks
                if robot not in self._floor_tracks: self._floor_tracks[robot]=SourceFloorTracks()
                chain=observation.get('capture_chain') or {}
                floor, floor_overlays=self._floor_tracks[robot].observe(depth=depth,K=K,T_local_camera=T,
                    stamp_ns=stamp,T_camera_base=observation.get('T_camera_base'),
                    base_frame=chain.get('base_frame',self.robots[robot].get('base_frame')))
                surfaces.extend(floor)
                track_overlays.extend(floor_overlays)
            if self.config.get('backend',{}).get('structural_walls',False):
                from collab_wall_tracks import SourceWallTracks
                if robot not in self._wall_tracks:self._wall_tracks[robot]=SourceWallTracks()
                chain=observation.get('capture_chain') or {}
                walls, wall_overlays=self._wall_tracks[robot].observe(depth,K,T,stamp,observation.get('T_camera_base'),
                    chain.get('base_frame',self.robots[robot].get('base_frame')))
                surfaces.extend(walls)
                track_overlays.extend(wall_overlays)
            if use_footprint:
                # Run after native mask/wall/part observation extraction, so
                # the experimental region cannot suppress independent tracking.
                possible={s for s,v in node.seg_support_voxels.items() if s not in node.entity_memory.segment_entity
                          and s not in node.entity_memory.split_exclusions and s not in node.entity_memory.assembly_exclusions
                          and 2<=len(v)<int(value('entity_reassoc_min_voxels')) and node.seg_last_obs_seq.get(s)==seq}
                dim=int(getattr(node,'dino_base_dim',0)) or None
                surfaces,part_mask_pairs,footprint_overlays=warp.footprints(
                    surfaces,part_mask_pairs,masks,uu,vv,node.last_observation_point_segments,dino[:,:dim],
                    clip,quality,possible,depth)
                result['preassignment_warp']=dict(warp.counts)
            if self.config.get('perception',{}).get('contrast_witnesses',False):
                from collab_contrast_witness import ContrastWitnesses, lift_pixels
                witness=getattr(node,'_contrast_witnesses',None)
                if witness is None:
                    witness=node._contrast_witnesses=ContrastWitnesses(
                        measured_recall=self.config['perception'].get('measured_part_recall',False))
                step=max(2,int(np.ceil(max(depth.shape[1]/240,depth.shape[0]/144))))
                extra,grids=witness.observe(stamp=stamp,depth=depth,K=K,pose=T,
                    masks=[m[::step,::step] if isinstance(m,np.ndarray) and m.shape==depth.shape else None
                           for m in masks[:96]],dense=dense,step=step,calibration=observation['calibration_id'])
                surfaces.extend(extra)
                footprint_overlays.extend(lift_pixels(grids,depth,step))
                result['contrast_witnesses']=dict(witness.diagnostics)
            surfaces,retained_ids=evidence_and_current_owners(surfaces)
            track_overlays=[overlay for overlay in track_overlays if overlay[0] in retained_ids]
            # The model's projected IDs and RGB must be the SAME capture. Store
            # no snapshot on the preview/rejected-pose branch; its newer camera
            # receipt must never make a previous mapped overlay appear fresh.
            projection=(projection_from_node(node,robot,session,rgb_stamp,received,bgr)
                        if getattr(node,'last_segment_projection_context',None) is not previous_projection else None)
            if projection is not None:
                if boundary_guard is not None and boundary_guard.veto:
                    from collab_surface_boundaries import suppress_boundary_projection
                    projection=suppress_boundary_projection(projection,boundary_guard.projection_veto(node))
                projection=add_mask_tracks(projection,track_overlays,depth.shape)
                if footprint_overlays:
                    from collab_shared_projection import add_scoped_footprints
                    projection=add_scoped_footprints(projection,[
                        (eid,pix) for eid,pix in footprint_overlays if eid in retained_ids],depth.shape)
                if self.config.get('perception',{}).get('record_camera_ownership',False):
                    # In-process immutable reference, NOT a rover/ROS packet.
                    # The backend encodes this only after keyframe admission.
                    result['_capture_camera_ownership']=projection
                with self._snapshot_lock:
                    self._shared_projections[robot]=projection
                if self.config['perception'].get('local_object_recovery',False):
                    # The immutable archived/shared projection above is already complete.
                    # Only this independent local camera may consume the recovery result.
                    mark=time.perf_counter()
                    self._update_recovery(node,robot,session,projection=projection,depth=depth,K=K,
                        T=T,bgr=bgr,stamp=stamp,masks=masks,observation=observation)
                    phases['local_object_recovery_ms']=(time.perf_counter()-mark)*1000
        else:
            if not preview_only and getattr(node,'_object_recovery',None) is not None:
                self._update_recovery(node,robot,session)
            if not preview_only and getattr(node,'_contrast_witnesses',None) is not None:
                # Break continuity without recycling any previously emitted ID.
                node._contrast_witnesses.reset_continuity()
            # These methods render camera-space diagnostics only. In particular
            # never call apply_semantic_result with an invented/frozen pose.
            if not preview_only and getattr(node,'_preassignment_warp',None) is not None:
                # A guard rejection breaks temporal continuity, even if the
                # next valid timestamp is still within the transport budget.
                node._preassignment_warp=None
            stage("camera_diagnostics_fusion_paused")
            node.publish_esam_mask_overlay(rgb, masks, rgb_header)
            node.publish_feature_diagnostics(rgb, masks, clip, dino, quality, dense, rgb_header)
        self._last[robot] = (seq, stamp, preview_only)
        if preview_only:
            self._preview_cache[robot] = dict(signature=signature, rgb=bgr.copy(), depth=depth.copy(), K=K.copy(),
                received_monotonic=received, features=(masks, scores, dense, dino, quality, clip), detail_count=detail_count)
        else:
            self._preview_cache.pop(robot, None)
        model_settings = {}
        for key in FEATURE_KEYS:
            try:
                model_settings[key] = value(key)
            except Exception:
                pass
        feature_id = "crossmaps_dino_clip_v1_" + hashlib.sha256(json.dumps(model_settings, sort_keys=True).encode()).hexdigest()[:20]
        if self.config.get('perception', {}).get('record_part_mask_pairs', False):
            result['part_mask_pairs'] = part_mask_pairs
        if self.config.get('perception', {}).get('record_capture_dino', False) and pose['integration_allowed']:
            # Reuse this RGB capture's feature grid, including on preview-cache
            # reuse. Never re-encode the image or store a dense grid in a keyframe.
            result['capture_dino_version'] = CAPTURE_DINO_VERSION
            attach_capture_dino([s for s in surfaces if not str(s.get('entity_id')).startswith(('floor:','wall:','mask:part:'))],dense,K)
        result.update(points_camera=points, colors=rgb[vv, uu].copy(), surfaces=surfaces,
                      global_descriptor=pooled_dino_descriptor(dense), feature_space_id=feature_id,
                      local_world_id=node.world_model_id, mask_count=len(masks), rgbd_detail_count=detail_count,
                      segment_count=len(node.seg_w), entity_count=len(node.entity_memory.records),
                      timings_ms=phases, visual_processed=True, map_integrated=pose["integration_allowed"],
                      inference_reused=reused, last_visual_stamp_ns=rgb_stamp,
                      last_integrated_stamp_ns=self._last_integrated.get(robot))
        result["processing_ms"] = (time.perf_counter() - started) * 1000
        with self._snapshot_lock:
            self._health[robot] = {"seq": seq, "stamp_ns": stamp, "session_id": session,
                                  "status": "preview_only" if preview_only else "processed" if pose["integration_allowed"] else "pose_rejected",
                                  "processing_ms": result["processing_ms"], "timings_ms": phases,
                                  "segments": result["segment_count"], "entities": result["entity_count"],
                                  "visual_processed": True, "map_integrated": pose["integration_allowed"],
                                  "last_visual_stamp_ns": rgb_stamp,
                                  "last_integrated_stamp_ns": self._last_integrated.get(robot),
                                  "pose_quality": pose, "device": str(node.device),
                                  "sam_available": node.esam_model is not None, "dino_available": node.dinov2_model is not None}
        return result

    @staticmethod
    def _surface_evidence(node, points, dino, quality, masks, uu, vv, *, record_parts=False):
        owners = np.asarray(getattr(node, "last_observation_point_segments", []), dtype=np.int32)
        if len(owners) != len(points):
            return [], []
        surfaces, pixels_by_sid = [], {}
        for sid in np.unique(owners[owners > 0]):
            selected = np.flatnonzero(owners == sid)
            if len(selected) < 3 or int(sid) not in node.seg_w:
                continue
            # Descriptor memory is local and bounded, but support is strictly
            # this observed surface; no historical geometry enters a keyframe.
            embedding = node.segment_dino_embedding(int(sid))
            if embedding is not None:
                embedding = np.asarray(embedding)[:int(getattr(node, "dino_base_dim", 0)) or None]
            clip = node.segment_embedding_and_coherence(int(sid))[0]
            eid = node._effective_entity_id(node.entity_memory.segment_entity.get(int(sid)))
            mask_quality = [float(quality[i]) for i, mask in enumerate(masks)
                            if i < len(quality) and np.count_nonzero(mask[vv[selected], uu[selected]]) >= 3]
            take = selected[np.linspace(0, len(selected) - 1, min(len(selected), 512), dtype=int)]
            if record_parts:
                mask_sample = selected[np.linspace(0, len(selected) - 1, min(len(selected), 180), dtype=int)]
                pixels_by_sid[str(sid)] = np.column_stack((uu[mask_sample], vv[mask_sample]))
            surfaces.append(dict(local_id=str(sid), entity_id=None if eid is None else str(eid),
                                 points_camera=points[take].copy(),
                                 dino=normalize_descriptor([] if embedding is None else embedding),
                                 clip=normalize_descriptor([] if clip is None else clip),
                                 quality=float(np.mean(mask_quality)) if mask_quality else 0.,
                                 support_points=len(selected), observation_support="accepted_current_depth"))
        # Record pre-existing segmentation evidence, not oracle labels or
        # additional model passes. Full masks never enter the keyframe store.
        if len(pixels_by_sid) < 2 or not len(masks):
            return surfaces, []
        if len(pixels_by_sid) >= 2:
            from collab_part_groups import mask_pairs_from_pixels
            return surfaces, mask_pairs_from_pixels(masks, pixels_by_sid)
        return surfaces, []

    def reset_maps(self):
        """Forget local geometry, identities and pose history, retaining loaded models.

        Called by an explicit dashboard rebuild, serialized against inference.
        No robot SLAM, TF, sensor, or actuator is changed.
        """
        with self._process_lock:
            old_nodes = tuple(self._nodes.values())
            self._nodes.clear()
            self._sessions.clear()
            self._last.clear()
            self._guards.clear()
            self._mask_tracks.clear()
            self._floor_tracks.clear()
            self._wall_tracks.clear()
            self._compact_tracks.clear()
            self._last_integrated.clear()
            self._preview_cache.clear()
            self._active_frames.clear()
            with self._snapshot_lock:
                self._images.clear()
                self._health.clear()
                self._shared_projections.clear()
                self._recovery_frames.clear()
                self._recovery_jpegs.clear()
                self._recovery_nodes.clear()
                self._recovery_errors.clear()
            for node in old_nodes:
                node.destroy_node()

    def close(self):
        with self._process_lock:
            for node in self._nodes.values():
                node.destroy_node()
            self._nodes.clear()
            self._models = None
            with self._snapshot_lock:
                self._recovery_frames.clear()
                self._recovery_jpegs.clear()
                self._recovery_nodes.clear()
                self._recovery_errors.clear()
            self._mask_tracks.clear()
            self._floor_tracks.clear()
            self._wall_tracks.clear()
            self._compact_tracks.clear()

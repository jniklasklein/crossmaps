"""Capture-time simulator TF evidence. No TF, robot pose, or ground truth writes.

An independently consistency-checked chain may be used by the pose guard to
test a map-frame rebase; a missing or mismatched chain cannot authorize one.
"""
import math
import numpy as np

from collab_geometry import valid_transform


def capture_chain(stamp_ns, base_frame, T_map_camera, T_camera_base, lookup_at_stamp):
    """Independently sample both links at the same capture stamp, not latest TF.

    Caller performs non-blocking reads on its own domain. If TF changed
    between lookups or is unavailable, omit the matrices, not the RGB-D pair.
    """
    audit = dict(stamp_ns=int(stamp_ns), base_frame=base_frame)
    if T_camera_base is None:
        return dict(audit, status='body_extrinsic_unavailable')
    if audit['stamp_ns'] <= 0:
        return dict(audit, status='invalid_capture_stamp')  # zero means "latest" in tf2
    try:
        map_odom = valid_transform(lookup_at_stamp('map', 'odom', stamp_ns))
        odom_base = valid_transform(lookup_at_stamp('odom', base_frame, stamp_ns))
        expected = valid_transform(T_map_camera) @ valid_transform(T_camera_base)
        if not np.allclose(map_odom @ odom_base, expected, atol=1e-4, rtol=0):
            return dict(audit, status='chain_mismatch')
    except (ValueError, TypeError, RuntimeError, ArithmeticError):
        return dict(audit, status='chain_unavailable')
    return dict(audit, status='available', T_map_odom=map_odom.tolist(), T_odom_base=odom_base.tolist())


def anchor_comparison(anchor, current):
    """No thresholds or causal verdict: report rotation, signed yaw and norm."""
    if not (anchor and current and anchor.get('status') == current.get('status') == 'available'
            and anchor['base_frame'] == current['base_frame'] and anchor['stamp_ns'] < current['stamp_ns']):
        return None
    def delta(key):
        change = np.linalg.inv(anchor[key]) @ current[key]
        return dict(translation_m=float(np.linalg.norm(change[:3, 3])),
                    rotation_deg=math.degrees(math.acos(float(np.clip((np.trace(change[:3,:3])-1.)/2.,-1.,1.)))),
                    yaw_deg=math.degrees(math.atan2(change[1,0], change[0,0])))
    return dict(anchor_stamp_ns=anchor['stamp_ns'], map_odom=delta('T_map_odom'), odom_base=delta('T_odom_base'))


def checked_chain(audit, stamp):
    """Optional provenance must never invalidate a usable mapping input."""
    if not isinstance(audit, dict) or type(stamp) is not int or stamp <= 0 or audit.get('stamp_ns') != stamp:
        return None
    frame = audit.get('base_frame')
    if not isinstance(frame, str) or not frame or len(frame) > 256:
        return None
    clean = dict(stamp_ns=stamp, base_frame=frame, status=audit.get('status'))
    if clean['status'] in ('chain_unavailable', 'chain_mismatch', 'body_extrinsic_unavailable'):
        return clean
    if clean['status'] != 'available':
        return None
    try:
        return dict(clean, T_map_odom=valid_transform(audit['T_map_odom']).tolist(),
                    T_odom_base=valid_transform(audit['T_odom_base']).tolist())
    except (KeyError, ValueError, TypeError, OverflowError):
        return dict(clean, status='chain_unavailable')

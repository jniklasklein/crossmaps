"""Adapt the two *public ROMAN demo* Kimera-Multi excerpts (ROS1 bags).

Use the camera and Kimera-VIO message headers, never the bag receive clock.
Select and seal captures before reading the authors' reference CSVs. No LiDAR,
cross-robot pose registration, GT-based sampling or trajectory corrections.

Dependencies: rosbags==0.10.11, scipy, opencv-python, numpy.
"""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import struct

import cv2
import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from s3e_extract import ground_origin


SOURCE = 'https://drive.google.com/drive/folders/1ANdi4IyroWzJmd85ap1V-IMF8-I9haUB'
ROBOTS = {'sparkal1': 'rover_a', 'sparkal2': 'rover_b'}
COLOR = 'color/image_raw/compressed'
DEPTH = 'depth/image_rect_raw'
CAMERA = {COLOR: 'CompressedImage', DEPTH: 'Image',
          'color/camera_info': 'CameraInfo', 'depth/camera_info': 'CameraInfo'}

VIO_GAP_NS = 500_000_000  # ~4 Hz keyframes, exclude multi-second outages
GT_GAP_NS = 250_000_000   # ~10 Hz reference, no extrapolation

# Public Drive file IDs, published byte sizes and SHA-256 of the first download.
FILES = {
    'sparkal1_camera.bag': ('1mVby2dkM9ZURGcAP7fcQ3nzBFOwJGVFU', 2166787293,
                            '3939653ea1658ed03d2965009d892bc5588027dc20761ca8d45fe4c8f8ed195f'),
    'sparkal2_camera.bag': ('1eJ3ozQZCJEtd20y2cWQRJEnSObAVKOUX', 2178099981,
                            'ba68241fa59dc1d5871816a9a9a4297d1077ccd1a22302256b2f952b30d1cc03'),
    'sparkal1_vio.bag': ('1SN0Y_jYYaTg9QYrfgQ1QhqWibfMSI9fv', 308407,
                         '05e95d5e162cbbfaa18708898b791041c7913de6dbfaeef4580a015ac6144244'),
    'sparkal2_vio.bag': ('1-ubVXZ1GP9WPmF5-mtRlbR_ZqECCg2fj', 315553,
                         '36d968d5988789d63e43a376405209e1e284bb9fb794dcfb4c94545ecba89d93'),
    'sparkal1_gt.csv': ('14uEvEXYRRrHPcQD38WQp2iYtHazahFHg', 151872,
                        'adad447f6fa3ef1824981bf5acf768e48f085542a4b2db6b750c0985476830fa'),
    'sparkal2_gt.csv': ('1Zl4Yr53LiZrm6xQSdjvKaRpo8TxqlipA', 150515,
                        '09b4bffbad521598619b6bd9a1cd7f23b6fb99efa6f97d3b96cd62d5e9932167'),
}

# Both excerpts' actual CameraInfo headers identify acl_jackal2, *not*
# sparkal1/2. Use that rig's optical-frame calibration (infrared1 == depth).
TF_SOURCE = ('https://github.com/plusk01/Kimera-Multi-Data/blob/parker/'
             'kmd_tools/src/kmd_tools/tfs/acl_jackal2.py')
T_DEPTH_COLOR = np.array([
    [.999997, -.000735409, -.00253088, .0591941364109516],
    [.000719014, .999979, -.00647257, .0000360944468411617],
    [.00253559, .00647073, .999976, -.000350560847437009],
    [0., 0., 0., 1.]])
T_DEPTH_COLOR[:3, :3] = Rotation.from_matrix(T_DEPTH_COLOR[:3, :3]).as_matrix()

# Kimera-VIO publishes body (IMU, optical axes). T_BS from
# https://github.com/MIT-SPARK/Kimera-Multi/blob/main/params/D455/LeftCameraParams.yaml
T_BODY_DEPTH = np.array([
    [.99985945, -.01443721, .00852319, -.02647408],
    [.01453776, .99982404, -.01185494, .00914898],
    [-.00835054, .01197718, .99989340, .02575617],
    [0., 0., 0., 1.]])
T_BODY_DEPTH[:3, :3] = Rotation.from_matrix(T_BODY_DEPTH[:3, :3]).as_matrix()


def checked(path):
    _, size, expected = FILES[path.name]
    if path.stat().st_size != size:
        raise ValueError(f'Unexpected file size: {path.name}')
    digest = sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(4 << 20), b''):
            digest.update(chunk)
    if digest.hexdigest() != expected:
        raise ValueError(f'Unexpected SHA-256: {path.name}')
    return path


def stamp(raw):
    """ROS1 std_msgs/Header begins with uint32 seq, seconds, nanoseconds."""
    sec, ns = struct.unpack_from('<II', raw, 4)
    if ns >= 1_000_000_000 or not sec:
        raise ValueError('Bad ROS header stamp')
    return sec * 1_000_000_000 + ns


def sample(rgb, depth, vio, count):
    """Uniform in valid frame number, exact RGB-D synchronization."""
    stamps = sorted(set(rgb).intersection(depth))
    valid = [s for s in stamps if vio.at(s) is not None]
    if not 1 <= count <= len(valid):
        raise ValueError(f'Cannot select {count} of {len(valid)} valid frames')
    return ([valid[i] for i in np.linspace(0, len(valid)-1, count).round().astype(int)],
            dict(rgb=len(rgb), depth=len(depth), synchronized=len(stamps),
                 covered=len(valid), selected=count))


class Trajectory:
    """Linear position + quaternion SLERP in a bounded timestamp bracket."""

    def __init__(self, rows, max_gap_ns):
        times, xyz, xyzw = zip(*sorted(rows))
        self.times = np.asarray(times, np.int64)
        self.xyz = np.asarray(xyz, float)
        self.max_gap_ns = max_gap_ns
        if (len(times) < 2 or np.any(np.diff(self.times) <= 0)
                or not np.isfinite(self.xyz).all() or not np.isfinite(xyzw).all()
                or not np.allclose(np.linalg.norm(xyzw, axis=1), 1., atol=.001)):
            raise ValueError('Invalid pose trajectory')
        self.rotation = Slerp(self.times - self.times[0], Rotation.from_quat(xyzw))

    def at(self, t):
        if not self.times[0] <= t <= self.times[-1]:
            return None
        i = max(1, self.times.searchsorted(t))
        a, b = self.times[i-1:i+1]
        if a < t < b and b - a > self.max_gap_ns:
            return None
        p = np.eye(4)
        p[:3, :3] = self.rotation(t - self.times[0]).as_matrix()
        p[:3, 3] = self.xyz[i-1] + (t-a)/(b-a) * (self.xyz[i] - self.xyz[i-1])
        return p


def local_origin(pose, height):
    """One rigid change of origin per robot, preserving gravity and motion."""
    forward = pose[:3, 2]
    if np.linalg.norm(forward[:2]) < .5:
        raise ValueError('Expected a forward-facing optical frame in a Z-up VIO world')
    local = np.eye(4)
    local[:3, :3] = Rotation.from_euler('z', -np.arctan2(forward[1], forward[0])).as_matrix()
    local[:3, 3] = -local[:3, :3] @ pose[:3, 3]
    local[2, 3] += height
    return local


def metres(msg):
    """Native D455 optical Z in mm (ROMAN params/demo/fastsam.yaml)."""
    if msg.encoding != '16UC1' or msg.step < msg.width * 2:
        raise ValueError('Expected 16UC1 depth')
    z = np.ndarray((msg.height, msg.width), '>u2' if msg.is_bigendian else '<u2',
                   msg.data, strides=(msg.step, 2))
    depth = z.astype(np.float32) / 1000
    depth[z == 65535] = 0
    return depth


def register(depth, K_depth, T_depth_color, K_color, shape):
    """Unproject optical Z, then z-buffer into the undistorted RGB grid."""
    y, x = np.nonzero(depth > 0)
    rays = np.column_stack((x, y, np.ones_like(x))) @ np.linalg.inv(K_depth).T
    points = rays * depth[y, x, None]
    color = (points - T_depth_color[:3, 3]) @ T_depth_color[:3, :3]
    pixels = color[color[:, 2] > 0] @ K_color.T
    z = pixels[:, 2]
    u, v = np.rint(pixels[:, :2]/z[:, None]).astype(int).T
    keep = (u >= 0) & (v >= 0) & (u < shape[1]) & (v < shape[0])
    out = np.full(shape, np.inf, np.float32)
    np.minimum.at(out, (v[keep], u[keep]), z[keep])
    out[np.isinf(out)] = 0
    return out


def vio_stream(reader, store, agent):
    topic = f'/{agent}/kimera_vio_ros/odometry'
    rows = []
    for c, _, raw in reader.messages():
        if c.topic != topic or c.msgtype != 'nav_msgs/msg/Odometry':
            raise ValueError(f'Unexpected VIO topic: {c.topic}')
        msg = store.deserialize_ros1(raw, c.msgtype)
        if (msg.child_frame_id != agent + '/realsense_base'
                or msg.header.frame_id != agent + '/odom'):
            raise ValueError('Unexpected VIO coordinate frames')
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        rows.append((stamp(raw), [p.x, p.y, p.z], [q.x, q.y, q.z, q.w]))
    return Trajectory(rows, VIO_GAP_NS)


def inventory(reader, store, agent):
    prefix = f'/{agent}/forward/'
    topics = {prefix + k: 'sensor_msgs/msg/' + t for k, t in CAMERA.items()}
    if {c.topic: c.msgtype for c in reader.connections} != topics:
        raise ValueError('Unexpected camera topics')
    images = {COLOR: set(), DEPTH: set()}
    info = {}
    for c, _, raw in reader.messages():
        name = c.topic[len(prefix):]
        if name in images:
            t = stamp(raw)
            if t in images[name]:
                raise ValueError('Duplicate camera stamp')
            images[name].add(t)
        elif name not in info:
            msg = store.deserialize_ros1(raw, c.msgtype)
            kind = name.split('/')[0]
            if ((msg.width, msg.height) != (640, 480)
                    or msg.header.frame_id != f'acl_jackal2/forward_{kind}_optical_frame'):
                raise ValueError('Unexpected rig for factory calibration')
            info[name] = msg
    color, depth = info['color/camera_info'], info['depth/camera_info']
    if (color.distortion_model != 'plumb_bob' or np.any(depth.D)
            or not np.allclose(depth.R.reshape(3, 3), np.eye(3))
            or not np.allclose(depth.P.reshape(3, 4)[:, :3], depth.K.reshape(3, 3))):
        raise ValueError('Unexpected camera model')
    return images, color, depth


def selected_pairs(reader, store, stamps):
    """Second pass: only keep the sampled ROS messages in memory."""
    pairs = {t: {} for t in stamps}
    channels = [c for c in reader.connections if c.topic.endswith((COLOR, DEPTH))]
    for c, _, raw in reader.messages(connections=channels):
        t = stamp(raw)
        if t in pairs:
            k = COLOR if c.topic.endswith(COLOR) else DEPTH
            pairs[t][k] = store.deserialize_ros1(raw, c.msgtype)
    for t, pair in pairs.items():
        yield t, pair[COLOR], pair[DEPTH]


def process(folder, out, store, agent, count):
    from rosbags.rosbag1 import Reader

    robot = ROBOTS[agent]
    with Reader(checked(folder / f'{agent}_vio.bag')) as reader:
        vio = vio_stream(reader, store, agent)
    with Reader(checked(folder / f'{agent}_camera.bag')) as reader:
        images, color, depth = inventory(reader, store, agent)
        stamps, counts = sample(images[COLOR], images[DEPTH], vio, count)
        K, Kd = color.K.reshape(3, 3), depth.K.reshape(3, 3)
        maps = cv2.initUndistortRectifyMap(K, color.D, None, K, (color.width, color.height),
                                          cv2.CV_32FC1)
        report = dict(agent=agent, robot_id=robot, counts=counts, K=K.tolist(),
                      color_D=color.D.tolist(), depth_K=Kd.tolist(), vio_rows=len(vio.times),
                      vio_max_gap_s=np.diff(vio.times).max()*1e-9, frames=[])
        for i, (t, jpeg, z) in enumerate(selected_pairs(reader, store, stamps)):
            image = cv2.imdecode(jpeg.data, cv2.IMREAD_COLOR)
            if (jpeg.header.frame_id != color.header.frame_id or z.header.frame_id != depth.header.frame_id
                    or image is None or image.shape[:2] != (color.height, color.width)
                    or (z.height, z.width) != (depth.height, depth.width)):
                raise ValueError('Inconsistent demo frame')
            rgb = cv2.cvtColor(cv2.remap(image, *maps, cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
            registered = register(metres(z), Kd, T_DEPTH_COLOR, K, rgb.shape[:2])
            pose = vio.at(t) @ T_BODY_DEPTH @ T_DEPTH_COLOR
            if i == 0:
                report['height_m'] = ground_origin(registered, K, pose[:3, :3])
                origin = local_origin(pose, report['height_m'])
            # The sessions are days apart. Interleave elapsed replay time, not
            # absolute dates; the true stamp stays available for scoring.
            elapsed = t - stamps[0] + 1
            capture = f'{robot}_{i:05d}'
            with (out / 'captures' / (capture + '.npz')).open('xb') as f:
                np.savez_compressed(f, rgb=rgb, depth=registered, K=K,
                                    T_local_camera=origin @ pose, robot=robot,
                                    index=elapsed*4 + list(ROBOTS).index(agent),
                                    stamp_ns=elapsed, source_stamp_ns=t, epoch=0, block=0)
            valid = registered[registered > 0]
            report['frames'].append(dict(capture=capture, stamp_ns=elapsed, source_stamp_ns=t,
                                         valid_fraction=valid.size / registered.size,
                                         median_depth_m=float(np.median(valid))))
        return report


def read_reference(path):
    # ROMAN params/demo/gt_pose.yaml col_nums: the CSV header says XYZW,
    # but the recorded order is WXYZ. Never pass label data into process().
    rows = []
    with path.open(newline='') as f:
        reader = csv.reader(f)
        if next(reader) != ['#timestamp_kf', 'x', 'y', 'z', 'qx', 'qy', 'qz', 'qw']:
            raise ValueError('Unexpected reference header')
        for t, x, y, z, w, qx, qy, qz in reader:
            rows.append((int(t), list(map(float, [x, y, z])), list(map(float, [qx, qy, qz, w]))))
    return Trajectory(rows, GT_GAP_NS)


def references(folder, out, report):
    # The demo CSVs don't explicitly identify the body origin. Use the
    # Kimera-Multi utility's base_link convention, and separately score
    # sensitivity to the possibility that the original LiDAR poses are given.
    # Neither reference influences estimation, capture selection or matching.
    flu_rdf = np.array([[0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
    color_lidar = np.eye(4)
    color_lidar[:3, :3] = Rotation.from_quat([-.50795, .522909, -.489745, -.478229]).as_matrix()
    color_lidar[:3, 3] = [.0410363, -.109472, -.0644936]
    transforms = {'reference': flu_rdf @ T_DEPTH_COLOR, 'reference_lidar': np.linalg.inv(color_lidar)}
    labels = {key: {} for key in transforms}
    for row in report['robots']:
        trajectory = read_reference(checked(folder / (row['agent'] + '_gt.csv')))
        row['reference_rows'] = len(trajectory.times)
        row['reference_max_gap_s'] = np.diff(trajectory.times).max()*1e-9
        row['associated'] = 0
        vertical = {key: [] for key in transforms}
        for frame in row['frames']:
            pose = trajectory.at(frame['source_stamp_ns'])
            row['associated'] += int(pose is not None)
            capture = frame['capture']
            with np.load(out / 'captures' / (capture + '.npz'), allow_pickle=False) as data:
                up = data['T_local_camera'][2, :3]
            for name, transform in transforms.items():
                labels[name][capture] = None
                if pose is not None:
                    ref = pose @ transform
                    labels[name][capture] = ref.tolist()
                    # Check axes against gravity; do not align or fit an offset.
                    vertical[name].append(np.degrees(np.arccos(np.clip(up @ ref[2, :3], -1, 1))))
        row['median_vertical_disagreement_deg'] = {
            key: float(np.median(v)) if v else None for key, v in vertical.items()}
    for name, value in labels.items():
        dest = out / (name + '.json')
        dest.write_text(json.dumps(value, allow_nan=False))
        report[name + '_sha256'] = sha256(dest.read_bytes()).hexdigest()


def adapt(folder, out, count=40):
    from rosbags.typesys import Stores, get_typestore

    cv2.setNumThreads(2)
    store = get_typestore(Stores.ROS1_NOETIC)
    out.mkdir()
    (out / 'captures').mkdir()
    report = dict(dataset='ROMAN Kimera-Multi demo', source=SOURCE,
                  files={k: dict(drive_id=v, bytes=n, sha256=h) for k, (v, n, h) in FILES.items()},
                  calibration=TF_SOURCE, rig='acl_jackal2', depth_scale=1000,
                  T_depth_color=T_DEPTH_COLOR.tolist(), T_vio_body_depth=T_BODY_DEPTH.tolist(),
                  registration='depth to rectified RGB, nearest optical Z, no filling or range crop',
                  color_frame='undistorted optical RDF', timing='exact header RGB-D, elapsed + 1 ns',
                  sampling='uniform synchronized frame indices with VIO', per_robot=count,
                  pose='Kimera VIO body to depth to color, first-frame XY+yaw, first-view height',
                  vio_max_bracket_ns=VIO_GAP_NS, reference_max_bracket_ns=GT_GAP_NS,
                  reference_frame='base_link (primary); lidar (sensitivity); CSV wxyz',
                  robots=[])
    for agent in ROBOTS:
        row = process(folder, out, store, agent, count)
        report['robots'].append(row)
        print(agent, row['counts'], 'initial height', row['height_m'], flush=True)
    references(folder, out, report)
    (out / 'adapter.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--count', type=int, default=40)
    adapt(**vars(parser.parse_args()))

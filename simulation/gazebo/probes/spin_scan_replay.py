"""Compare the installed laser SLAM's response to the same stationary pivot.

No Gazebo, dashboard, robot control or GT pose topic. Two disposable localhost
ROS domains receive only a clock, a wheel TF with injected slip and synthetic
laser ranges from a rectangular room. The actual heading is evaluation-only.
Run with the same ROS Python as the simulator; outputs JSON on stdout.
"""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
from run import apply_environment, environments, stop_owned
from scan_tracking import FRAME as TRACK_FRAME, FRONT_X_M as FRONT_X

N = 720
ANGLES = np.arange(N) * (2*math.pi/N) - math.pi


def ranges(x, yaw):
    # Offset asymmetric room; keep sensor offset the same in both SLAM arms.
    dx, dy = np.cos(ANGLES+yaw), np.sin(ANGLES+yaw)
    lx, ly = x+.040275*math.cos(yaw), .040275*math.sin(yaw)
    with np.errstate(divide='ignore', invalid='ignore'):
        tx = np.where(dx > 0, 3.3-lx, -2.7-lx)/dx
        ty = np.where(dy > 0, 2.3-ly, -1.4-ly)/dy
    return np.minimum(tx, ty).astype(np.float32).tolist()


def run_arm(tmp, domain, frame, travel_m):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from geometry_msgs.msg import TransformStamped
    from geometry_msgs.msg import PoseWithCovarianceStamped
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import LaserScan
    from tf2_msgs.msg import TFMessage
    from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster
    from builtin_interfaces.msg import Time
    from rclpy.time import Time as RosTime
    if domain not in (93, 94):
        raise ValueError('This replay is for isolated localhost domains 93 and 94 only')
    import os
    os.environ['ROS_DOMAIN_ID'] = str(domain)
    rclpy.init(args=[], domain_id=domain)
    node = rclpy.create_node('offline_pivot_replay')
    clock = node.create_publisher(Clock, '/clock', qos_profile_sensor_data)
    scan = node.create_publisher(LaserScan, '/scan', qos_profile_sensor_data)
    tf = TransformBroadcaster(node)
    static = StaticTransformBroadcaster(node)
    def transform(a,b,x,z,yaw,stamp):
        m = TransformStamped()
        m.header.stamp, m.header.frame_id, m.child_frame_id = stamp, a, b
        m.transform.translation.x, m.transform.translation.z = float(x),float(z)
        m.transform.rotation.z, m.transform.rotation.w = math.sin(yaw/2),math.cos(yaw/2)
        return m
    static.sendTransform([transform('base_footprint', TRACK_FRAME, FRONT_X,0,0,Time()),
                          transform('base_footprint','laser_frame',.040275,.148,0,Time())])
    corrections, poses = [], []
    def receive(msg):
        for v in msg.transforms:
            if v.header.frame_id == 'map' and v.child_frame_id == 'odom':
                q = v.transform.rotation
                corrections.append(math.degrees(math.atan2(2*q.w*q.z, 1-2*q.z*q.z)))
    node.create_subscription(TFMessage, '/tf', receive, 100)
    node.create_subscription(PoseWithCovarianceStamped, '/pose',
        lambda msg: poses.append(RosTime.from_msg(msg.header.stamp).nanoseconds), 100)
    program = Path(sys.executable).parent.parent / 'lib/slam_toolbox/async_slam_toolbox_node'
    cmd = [str(program), '--ros-args','--params-file', str(SIM/'slam_params.yaml')]
    if frame=='base_footprint':
        cmd.extend(['-p',f'base_frame:={frame}','-p',f'minimum_travel_distance:={travel_m}'])
    else:
        import yaml
        actual=yaml.safe_load((SIM/'slam_params.yaml').read_text())['slam_toolbox']['ros__parameters']
        if (actual['base_frame'],actual['minimum_travel_distance'])!=(frame,travel_m):
            raise ValueError('Treatment config and replay disagree')
    def spin(seconds):
        deadline=time.monotonic()+seconds
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.005)
    child = None
    try:
        with (tmp/f'slam-{domain}.log').open('w') as log:
            child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            deadline=time.monotonic()+8
            while not scan.get_subscription_count() and time.monotonic()<deadline and child.poll() is None:
                spin(.05)
            if not scan.get_subscription_count():
                raise RuntimeError('No private scan reader: '+(tmp/f'slam-{domain}.log').read_text()[-600:])
            for i in range(110):
                # 2s parked, 2s forward to fill the scan buffer, 4s spin,
                # then 3s parked with a persistent 20-degree encoder error.
                x = min(max((i-20)*.02, 0),.4)
                frac = min(max((i-40)/40., 0),1.)
                yaw=math.radians(-80*frac); wheel=math.radians(-100*frac)
                stamp = Time(sec=10+i//10, nanosec=i%10*100_000_000)
                clock.publish(Clock(clock=stamp))
                tf.sendTransform(transform('odom','base_footprint',x,0,wheel,stamp))
                s=LaserScan()
                s.header.stamp,s.header.frame_id=stamp,'laser_frame'
                s.angle_min,s.angle_max,s.angle_increment=-math.pi,float(ANGLES[-1]),2*math.pi/N
                s.range_min,s.range_max,s.scan_time=.12,12.,.1
                s.ranges=ranges(x,yaw)
                scan.publish(s)
                spin(.045)
            spin(.3)
            if not poses or not corrections:
                raise RuntimeError('No scored map TF/scan updates: '+(tmp/f'slam-{domain}.log').read_text()[-600:])
            return dict(frame=frame, distance_gate_m=travel_m, wheel_error_deg=-20.,
                        accepted_spin_scans=sum(14_000_000_000<p<=18_000_000_000 for p in poses),
                        accepted_parked_scans=sum(p>18_100_000_000 for p in poses),
                        final_map_yaw_error_deg=corrections[-1]-20.)
    finally:
        if child is not None:
            stop_owned([('isolated laser replay', child)],grace=3)
        node.destroy_node()
        rclpy.shutdown()


def main():
    with tempfile.TemporaryDirectory(prefix='crossmaps-yaw-') as dest:
        tmp=Path(dest)
        _, env=environments(sys.executable,tmp)
        env['AMENT_PREFIX_PATH']=str(Path(sys.executable).parent.parent)
        apply_environment(env)
        arms=[run_arm(tmp,93,'base_footprint',.04), run_arm(tmp,94,TRACK_FRAME,.008)]
        print(json.dumps(arms, indent=2, allow_nan=False))
        if not (abs(arms[0]['final_map_yaw_error_deg'])>15
                and abs(arms[1]['final_map_yaw_error_deg'])<3
                and arms[1]['accepted_spin_scans']>=5 and not arms[1]['accepted_parked_scans']):
            raise SystemExit('Treatment did not pass the isolated pivot control.')


if __name__=='__main__':
    main()

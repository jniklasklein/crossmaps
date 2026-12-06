"""Static planar reference used only by the simulated laser SLAM.

Local odometry, Nav2 footprints, camera extrinsics and evaluation continue to
refer to base_footprint. This is a rigid offset, not a localization sensor.
"""
FRAME = "sim_front_axle_ground"
# From the supplied UGV CAD: footprint->base_link x + front wheel center x.
FRONT_X_M = .000460087791654118 + .0855

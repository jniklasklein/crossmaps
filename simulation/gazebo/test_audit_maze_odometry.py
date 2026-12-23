import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).parent/'probes'))
from audit_maze_odometry import alignment_change, audit, errors


def pose(x,y,yaw):
    a=np.deg2rad(yaw)
    H=np.eye(4)
    H[:2,:2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]]
    H[:2,3]=[x,y]
    return H


class PoseAuditTests(unittest.TestCase):
    def test_wrapped_heading_and_position_lever_arm(self):
        self.assertAlmostEqual(errors(pose(0,0,179),pose(0,0,-179))[1],-2.)
        # A disagreement about yaw at the origin has no origin displacement,
        # but maps a base two metres away to a different position.
        d=alignment_change(np.eye(4),pose(0,0,90),pose(2,0,0))
        self.assertAlmostEqual(d['origin_shift_m'],0)
        self.assertAlmostEqual(d['base_error_if_reference_kept_m'],np.sqrt(8))
        self.assertAlmostEqual(d['abs_transform_yaw_change_deg'],90)

    def test_source_gauges_and_nontrivial_optical_mount(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            ext=pose(.2,-.8,90)
            ext[:3,:3]=np.array([[0,0,1],[-1,0,0],[0,-1,0]])
            manifest=dict(mode='isolated_gazebo_whole_maze_systematic_bursts',
                          route_run_id='sim',route_status='completed',robots={},T_base_camera={},local_pose_source='test',
                          route_windows=[dict(id='reading_nook',kind='rendezvous',start_ns=1,end_ns=1),
                                         dict(id='pump',kind='rendezvous',start_ns=2,end_ns=2)])
            for r,origin in [('rover_a',pose(3,8,-70)),('rover_b',pose(-1,-6,177))]:
                (root/r).mkdir()
                (root/'evaluation'/r).mkdir(parents=True)
                manifest['T_base_camera'][r]=ext.tolist()
                manifest['robots'][r]=[]
                for t,L in enumerate([pose(.5,.4,32),pose(10,8,119)],1):
                    rel=f'{r}/{t}.npz'
                    manifest['robots'][r].append(dict(stamp_ns=t,path=rel))
                    np.savez(root/rel,stamp_ns=t,T_local_camera=L@ext)
                    np.savez(root/'evaluation'/rel,T_world_camera=origin@L@ext)
            (root/'manifest.json').write_text(json.dumps(manifest))
            rep=audit(root)
            for s in rep['per_rover'].values():
                self.assertAlmostEqual(s['translation_rmse_m'],0.)
                self.assertAlmostEqual(s['yaw_rmse_deg'],0.)
            self.assertAlmostEqual(rep['holds'][1]['versus_reading_nook']['base_error_if_reference_kept_m'],0.)


if __name__=='__main__': unittest.main()

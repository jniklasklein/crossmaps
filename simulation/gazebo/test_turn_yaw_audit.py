import unittest

from probes.turn_yaw_audit import intervals


class YawAuditTests(unittest.TestCase):
    def test_wraparound_slip_then_correction_outside_turn_bin(self):
        def row(i,gt,odom,correction):
            return dict(id=str(i),stamp_ns=i,session='b',truth=gt,local=odom+correction,
                        odom=odom,map_odom=correction)
        report=intervals([row(1,-170,-170,0),row(2,150,130,0),row(3,151,131,20)])
        self.assertEqual(report['directions']['right']['local_rmse_deg'],20.)
        first,second=report['intervals']
        self.assertEqual((first['truth_turn_deg'],first['wheel_error_deg'],first['map_correction_deg']),(-40.,-20.,0.))
        self.assertEqual((second['direction'],second['wheel_error_deg'],second['map_correction_deg']),('other',0.,20.))
        self.assertEqual(second['remaining_local_minus_tf_change_deg'],0.)

    def test_absent_chain_is_not_a_zero_error_and_sessions_never_mix(self):
        a=dict(id='a',stamp_ns=1,session='a',truth=0,local=0,odom=None,map_odom=None)
        b=dict(a,id='b',stamp_ns=2,truth=90,local=88)
        report=intervals([b,a])
        self.assertEqual(report['pairs_with_chain'],0)
        self.assertNotIn('wheel_error_deg',report['intervals'][0])
        self.assertEqual(report['directions']['left']['local_rmse_deg'],2.)
        with self.assertRaises(ValueError):
            intervals([a,dict(b,session='other')])

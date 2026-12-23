import unittest

from collab_config import validate_config


class PreassignmentConfigTests(unittest.TestCase):
    def test_part_arbitration_requires_sim_time_and_implies_recovery(self):
        opts={'perception':{'arbitrate_local_parts':True},'input':{'use_sim_time':True}}
        self.assertFalse(validate_config({})['perception']['arbitrate_local_parts'])
        self.assertTrue(validate_config(opts)['perception']['local_object_recovery'])
        with self.assertRaisesRegex(ValueError,'simulation-only'):
            validate_config({'perception':opts['perception']})
        with self.assertRaisesRegex(ValueError,'must be boolean'):
            validate_config({'perception':{'arbitrate_local_parts':'yes'}})

    def test_retired_parent_experiment_can_open_an_old_recording(self):
        source={'perception':{'local_part_parents':True}}
        self.assertNotIn('local_part_parents',validate_config(source)['perception'])
        self.assertEqual(source,{'perception':{'local_part_parents':True}})
        with self.assertRaises(ValueError):
            validate_config({'perception':{'local_part_parents':'true'}})

    def test_allocator_is_explicitly_opt_in(self):
        self.assertFalse(validate_config({})['perception']['preassignment_depth_warp'])
        self.assertTrue(validate_config({'perception': {'preassignment_depth_warp': True}})
                        ['perception']['preassignment_depth_warp'])
        with self.assertRaises(ValueError):
            validate_config({'perception': {'preassignment_depth_warp': 'false'}})

    def test_rejected_birth_variants_not_exposed_in_live_config(self):
        with self.assertRaises(ValueError):
            validate_config({'perception': {'compact_warp_birth': True}})

import unittest

from collab_config import validate_config


class PreassignmentConfigTests(unittest.TestCase):
    def test_allocator_is_explicitly_opt_in(self):
        self.assertFalse(validate_config({})['perception']['preassignment_depth_warp'])
        self.assertTrue(validate_config({'perception': {'preassignment_depth_warp': True}})
                        ['perception']['preassignment_depth_warp'])
        with self.assertRaises(ValueError):
            validate_config({'perception': {'preassignment_depth_warp': 'false'}})

    def test_rejected_birth_variants_not_exposed_in_live_config(self):
        with self.assertRaises(ValueError):
            validate_config({'perception': {'compact_warp_birth': True}})

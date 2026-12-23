import copy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).parent/'probes'))
from compare_maze_arms import compare


def arm():
    score = dict(scope={'primary_eligible':True}, visibility_inventory={'jointly_visible':3},
                 object_end_state={'tile_atrium/can':'both_local','pump_gallery/motor':'shared',
                 'architecture/floor/parquet':'shared'}, global_objects={'bilateral_local':3},
                 terminal_published_groups=dict(agreeing=2,wrong=0,unknown=1),
                 causal_instance_views={'global_views':dict(clean_shared=4,eligible_instance_views=25,
                                                            conflicting_published_support=0)},
                 macro_furnished_zones={'mean_shared_recall':.5})
    return dict(clip_manifest_sha256='a'*64,config_sha256='c'*64,captures=40,
                feature_spaces=['same'],mask_channel='native',retention_policy='unmodified',whole_route=score)


class CompareMazeArms(unittest.TestCase):
    def test_gain_in_atrium_does_not_establish_gain_elsewhere(self):
        a = arm()
        b = copy.deepcopy(a)
        b['whole_route']['object_end_state']['tile_atrium/can'] = 'shared'
        q = compare(a,b)
        self.assertEqual(q['all_objects']['gained'], ['tile_atrium/can'])
        self.assertFalse(q['positive_net_even_omitting_any_one_furnished_zone'])
        self.assertEqual(q['furnishings_omitting_each_zone']['tile_atrium']['eligible'], 1)

    def test_net_zero_does_not_hide_loss(self):
        a, b = arm(), arm()
        b['whole_route']['object_end_state'].update({'tile_atrium/can':'shared','pump_gallery/motor':'one_local'})
        q = compare(a,b)
        self.assertEqual(q['all_objects']['net'], 0)
        self.assertEqual(q['all_objects']['lost'], ['pump_gallery/motor'])

    def test_mismatched_clips_or_short_runs_never_paired(self):
        a,b = arm(),arm()
        b['clip_manifest_sha256'] = 'b'*64
        with self.assertRaises(ValueError): compare(a,b)
        b = arm()
        b['whole_route']['scope']['primary_eligible'] = False
        with self.assertRaises(ValueError): compare(a,b)
        b = arm()
        b['whole_route']['causal_instance_views']['global_views']['eligible_instance_views'] -= 1
        with self.assertRaises(ValueError): compare(a,b)

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent/'probes'))
from score_owner_conversion import conversion, explain_misses


class ConvertedOwners(unittest.TestCase):
    def run_trace(self, observations, changes):
        order = list(map(str, range(len(observations))))
        robots = {f:'ab'[int(f)%2] for f in order}
        visible = {r:{f:{'crate','pot'} for f in order if robots[f]==r} for r in 'ab'}
        return conversion(order, robots, visible, dict(zip(order,observations)),
                          [(f,changes.get(int(f),[])) for f in order])

    def test_published_id_not_backdated_and_withdrawal_is_not_a_local_failure(self):
        obs = [{'x':'crate'},{'y':'crate'}]*3
        out = self.run_trace(obs,{4:[('x','g'),('y','g')],5:[('y',None)]})
        c = out['objects']['crate']
        self.assertEqual((c['first_both_local'],c['first_shared'],c['losses_while_both_local']),(4,5,1))
        self.assertEqual(out['final_states'],{'both_local':1,'neither_local':1})

    def test_neighbor_in_same_group_is_not_credited_unknowns_do_not_vote(self):
        obs = [{'x':'crate','p':'pot'},{'y':'crate','q':None}]*2
        out = self.run_trace(obs,{0:[('x','g'),('p','g')],1:[('y','g'),('q','g')]})
        self.assertEqual(out['final_states'],{'conflicting_group':1,'one_local':1})
        self.assertEqual(out['ever_shared'],0)

    def test_single_or_mixed_source_measurements_not_two_good_local_ids(self):
        obs = [{'x':'crate'},{'y':'crate'},{'x':None},{'y':'crate'}]
        out = self.run_trace(obs,{1:[('x','g'),('y','g')]})
        self.assertEqual(out['objects']['crate']['final_state'],'one_local')

    def test_published_alias_is_eligible_even_without_its_own_cross_rover_edge(self):
        obs = [{'x':'crate'},{'y':'crate'}]*2
        out = self.run_trace(obs,{3:[('x','original'),('x-alias','original'),('y','original')]})
        self.assertEqual(out['objects']['crate']['final_shared_ids'],['original'])

    def test_strongest_same_instance_pair_counts_once_never_credit_neighbor_or_structure(self):
        names={'crate','pot','architecture/floor/main'}
        result={'objects':{n:{'final_state':'both_local'} for n in names}}
        measured={str(i):{'a':'crate','b':'crate','p':'pot','half':None} for i in range(2)}
        stages={'scheduled':{('a','b'),('a','p')},'certificate':{('half','b'),('a','p')}}
        audit=explain_misses(result,measured,stages)
        self.assertEqual(audit['furthest_stage'],{'crate':'scheduled','pot':'no_pair_in_object_matcher'})

from collections import Counter
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent / 'probes'))
from score_scene_graph import continuity, online_score, terminal_score, validated_scene_history, publish_sidecar, effective_cutoff_groups


def points(name):
    return [Counter({name: 10}), 10]


class SceneGraphJudge(unittest.TestCase):
    def test_explicitly_vetoed_edge_is_not_an_effective_group_even_if_still_accepted(self):
        actual=dict(id='A',members=[dict(id='x'),dict(id='y')])
        link=dict(members=['x','y'],state='accepted',active=True,compatible_current=True,alignment_valid=True)
        conflict=dict(link,members=['x','neighbor'],reason='same_source_identity_conflict')
        value=dict(global_entities=[actual,dict(id='B',members=[dict(id='neighbor')])],entity_links=[link,conflict])
        self.assertEqual(effective_cutoff_groups(value),[actual])
        with self.assertRaises(ValueError): effective_cutoff_groups(dict(value,entity_links=[conflict]))
        with self.assertRaises(ValueError): effective_cutoff_groups(dict(value,entity_links=[link,dict(conflict,reason=None)]))

    def test_observed_scene_history_is_not_interchangeable_with_native_owners(self):
        data = dict(schema=1, run_id='run', kind='terminal_estimator_geometry', manually_edited=False, frames={'a':1,'b':1})
        u,g='a'*20,'b'*20
        steps=[['a',[[u,g]]],['b',[[u,None]]]]
        hist=dict(kind='post_capture_scene_shared_owners_v1',steps=steps)
        test=lambda **kw: validated_scene_history(dict(data,**kw),'run',['a','b'])[0]
        self.assertIsNone(test(native_owner_history=hist))
        self.assertEqual(test(scene_owner_history=hist),steps)
        self.assertIsNone(test(scene_owner_history=dict(hist,steps=steps[::-1])))
        self.assertIsNone(test(scene_owner_history=dict(hist,steps=[['a',[[u,None]]],['b',[]]])))
        self.assertIsNone(test(scene_owner_history=dict(hist,kind='post_capture_confirmed_owners_v1')))

    def test_sidecar_is_idempotent_and_will_not_replace_another_cutoff_or_follow_a_link(self):
        with tempfile.TemporaryDirectory() as tmp, patch('score_scene_graph.SIM',Path(tmp)):
            folder=Path(tmp)/'.runtime'/'20261129-111111-111'
            folder.mkdir(parents=True)
            score=dict(schema=1,kind='ground_truth_scene_graph_evaluation',run_id=folder.name,
                cutoff_sha256='a'*64,capture_order_sha256='b'*64)
            dest=publish_sidecar(folder,score)
            stamp=dest.stat().st_mtime_ns
            self.assertEqual(publish_sidecar(folder,score).stat().st_mtime_ns,stamp)
            publish_sidecar(folder,dict(score,refreshed=True))
            with self.assertRaises(ValueError): publish_sidecar(folder,dict(score,cutoff_sha256='x'*64))
            dest.unlink()
            dest.symlink_to(folder/'probe-estimator-cutoff.json')
            with self.assertRaises(ValueError): publish_sidecar(folder,score)

    def test_scope_splits_switches_and_gaps(self):
        result = continuity([
            ('s', {'crate'}, {'u': 'crate'}),
            ('s', {'crate'}, {'v': 'crate', 'w': 'crate'}),
            ('s', set(), {}),
            ('s', {'crate'}, {'w': 'crate'}),
            ('new-session', {'crate'}, {'w2': 'crate'})])
        self.assertEqual(result['views_with_multiple_ids'], 1)
        self.assertEqual(result['adjacent_disjoint_ids'], 1)
        self.assertEqual(result['reacquired_transitions'], 1)
        self.assertEqual(result['reacquired_disjoint_ids'], 0)
        self.assertEqual(result['instances_with_multiple_ids'], 1)

    def test_shared_score_cannot_backdate_acquisition_or_ignore_withdrawal(self):
        frames = ['a1','b1','a2','b2','a3']
        sources = {f:(f[0], 's') for f in frames}
        visibility = {r:{f:{'crate'} for f in frames if f[0]==r} for r in 'ab'}
        samples = {f:{f[0]+'7': points('crate')} for f in frames}
        steps = [(f, []) for f in frames]
        steps[2] = ('a2', [('a7','g'),('b7','g')])
        steps[4] = ('a3', [('a7',None),('b7',None)])
        _, result = online_score(frames,samples,visibility,sources,steps)
        self.assertEqual(result['eligible_same_instance_cross_source_view_pairs'], 6)
        self.assertEqual(result['confirmed_same_id_view_pairs'], 1)
        self.assertEqual(result['correct_view_pairs'], 1)
        self.assertIsNone(online_score(frames,samples,visibility,sources,None)[1])
        samples['b2'] = {'b7': points('pot')}
        visibility['b']['b2'] = {'pot'}
        result=online_score(frames,samples,visibility,sources,steps)[1]
        self.assertEqual(result['precision'],0)
        self.assertEqual(result['incorrect_examples'],[dict(shared_ids=['g'],common_id_count=1,
            source=dict(robot='a',session='s',capture='a2',truth_instance='crate'),
            target=dict(robot='b',session='s',capture='b2',truth_instance='pot'))])
        self.assertFalse(result['incorrect_examples_truncated'])

    def test_wrong_witness_sample_is_bounded_without_clipping_actual_error_count(self):
        frames=[r+str(i) for i in range(4) for r in 'ab']
        src={f:(f[0],'s') for f in frames}
        label={'a':'left pot','b':'middle pot'}
        vis={r:{f:{label[r]} for f in frames if f[0]==r} for r in 'ab'}
        pts={f:{f[0]:points(label[f[0]])} for f in frames}
        steps=[(f,[('a','g'),('b','g')] if i==0 else []) for i,f in enumerate(frames)]
        out=online_score(frames,pts,vis,src,steps)[1]
        self.assertEqual(out['incorrect_view_pairs'],16)
        self.assertEqual(len(out['incorrect_examples']),8)
        self.assertEqual(len({(x['source']['capture'],x['target']['capture']) for x in out['incorrect_examples']}),8)
        self.assertTrue(out['incorrect_examples_truncated'])

    def test_relation_name_cannot_be_learned_from_test_capture_alone(self):
        def run(n, corrupt=False):
            order = [str(i) for i in range(n)]
            sources = {f:('r','s') for f in order}
            views = {'r': {f:{'pot','can','unowned'} for f in order}}
            graph = dict(nodes=[dict(id=k,scope='local',members=[dict(id=k)]) for k in 'xy'],
                         edges=[dict(type='co_observed',source='x',target='y',witnesses=order[:2])])
            samples = {f:{'x':points('pot'), 'y':points('can')} for f in order}
            if corrupt:
                samples['0']['y'] = points('pot')
            return terminal_score(graph, order, samples, views, sources)['co_observed']
        abstain = run(2)
        self.assertEqual(abstain['eligible_truth_pairs'], 3)
        self.assertEqual(abstain['insufficient_evidence_edges'], 1)
        self.assertIsNone(abstain['precision_on_adjudicated'])
        good = run(3)
        self.assertEqual(good['distinct_true_pairs_recovered'], 1)
        self.assertEqual(good['precision_on_adjudicated'], 1)
        self.assertEqual(run(5, True)['contradicted_edges'], 1)

    def test_mixed_shared_node_is_not_a_correct_repeatable_node(self):
        frames = ['a1','a2','b1','b2']
        samples = {f:{f[0]:points('pot' if f[0]=='a' else 'can')} for f in frames}
        vis = {r:{f:{'pot','can'} for f in frames if f[0] == r} for r in 'ab'}
        graph = dict(nodes=[dict(id='g',scope='shared', members=[{'id':'a'}, {'id':'b'}])], edges=[])
        result = terminal_score(graph, frames, samples, vis, {f:(f[0],'s') for f in frames})
        self.assertEqual(result['shared_nodes_by_two_source_agreement'], {'correct':0, 'wrong':1, 'unscored':0})
        self.assertEqual(result['wrong_shared_node_examples'],[dict(shared_id='g',endpoints=[
            dict(robot='a',truth_instance='pot',witness_captures=['a1','a2'],named_captures=2),
            dict(robot='b',truth_instance='can',witness_captures=['b1','b2'],named_captures=2)])])
        self.assertEqual(result['confirmed_distinct_instances'], 0)
        self.assertEqual(result['jointly_visible_instances'], 2)

    def test_pooled_same_view_neighbor_conflict_is_still_visible(self):
        order=['1','2','3']
        samples={f:{'u':points('pot1'),'v':points('pot2')} for f in order}
        graph=dict(nodes=[dict(id='g',scope='local',members=[dict(id=u,robot_id='r',session_id='s') for u in 'uv'])],edges=[])
        vis={'r':{f:{'pot1','pot2'} for f in order}}
        result=terminal_score(graph,order,samples,vis,{f:('r','s') for f in order})
        self.assertEqual(result['source_alias_pairs'],dict(correct=0,wrong=1,unscored=0))
        self.assertEqual(result['same_view_node_collisions']['count'],3)


if __name__ == '__main__':
    unittest.main()

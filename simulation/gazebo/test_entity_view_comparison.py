from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from compare_entity_view_memory import effective_edges, predictor
from collab_backend import Backend


class EntityViewComparison(unittest.TestCase):
    def test_seeding_both_arms_cannot_modify_other_decisions_or_recordings(self):
        source=Backend()
        links={'l':{'state':'accepted','witnesses':['f']}}
        registry={'a':{'order':1}}
        a=predictor(source,False,links,registry)
        b=predictor(source,True,links,registry)
        self.assertIsNone(b.store_dir)
        b.entity_links['l']['witnesses'].clear()
        b.entity_registry['a']['order']=8
        self.assertEqual(a.entity_links,links)
        self.assertEqual(links['l']['witnesses'],['f'])
        self.assertEqual(registry['a']['order'],1)
        self.assertFalse(a.config['entity_view_diversity'])
        self.assertTrue(b.config['entity_view_diversity'])

    def test_cannot_count_historical_or_conflicting_joins(self):
        a=dict(id='ok',members=['a','b'],state='accepted',active=True,compatible_current=True,alignment_valid=True)
        s=dict(global_entities=[dict(id='g',members=[dict(id='a'),dict(id='b')]),dict(id='h',members=[dict(id='c')])],
               entity_links=[a,dict(a,id='expired',compatible_current=False),dict(a,id='conflict',members=['a','c']),
                             dict(a,id='missing',members=['f','z'])])
        self.assertEqual(effective_edges(s),['ok'])

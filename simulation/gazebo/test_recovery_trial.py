"""Protocol invariants for offline recovery benchmarks, independent of matcher success."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parent/'probes'))
from recovery_trial import clean_loop, replay_decisions


def edge(k,a,b):
    return dict(id=k,source_frame=a,target_frame=b,kind='loop',state='accepted',
                active=True,corroborations=100,operator_decision=True)


class RevisionProtocolTests(unittest.TestCase):
    def test_checkpoint_decisions_and_operator_pins_do_not_leak(self):
        raw=edge('s','a','b')
        self.assertEqual(clean_loop(raw),dict(id='s',source_frame='a',target_frame='b',
                         kind='loop',state='verified',active=False,corroborations=1))
        self.assertTrue(raw['operator_decision'])

    def test_only_two_endpoint_capture_prefix_and_previous_decision_are_visible(self):
        frames={k:dict(id=k,stamp_ns=t) for k,t in zip('abcdz',[10,20,30,40,100])}
        loops={e['id']:e for e in [edge('s','b','a'),edge('late','a','d'),edge('c','c','b')]}
        expected=[({'a','b'},{'s'},None,'keep'),({'a','b','c'},{'s','c'},'keep','withdraw'),
                  ({'a','b','c','d'},{'s','c','late'},'withdraw','switch')]
        def decision(f,e,sessions,prior):
            visible,eligible,prev,next_action=expected.pop(0)
            self.assertEqual(set(f),visible)
            self.assertEqual(set(e),eligible)
            self.assertEqual(None if prior is None else prior['action'],prev)
            self.assertEqual({k for k,v in e.items() if v['active']},set() if prev=='withdraw' else {'s'})
            return dict(action=next_action,selected=['late'] if next_action=='switch' else [])
        got=replay_decisions(frames,loops,['A','B'],'s',decision)
        self.assertEqual([x['selected'] for x in got],[['s'],[],['late']])
        self.assertTrue(all(v['active'] for v in loops.values()))

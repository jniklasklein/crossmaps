import unittest
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import assignment_audit34 as audit


def check(index, **pairs):
    rows = {k: [list(p) for p in v] for k, v in pairs.items()}
    return dict(check=index, q='q', t=str(index), rows=rows,
                affinity={k: [.8] * len(v) for k, v in rows.items()},
                votes={k: [.6] * len(v) for k, v in rows.items()},
                score={k: .5 for k in rows})


class AssignmentAuditTests(unittest.TestCase):
    def test_refuse_mutated_predictions_before_reference_access(self):
        args = SimpleNamespace(output=Path('unused'))
        pool = Mock()
        with patch.object(audit.old.sim, 'sha', return_value='digest'), \
                patch.object(audit.old, '_read', return_value={'recordings': {'room0': 'old'}}), \
                patch.object(audit, 'inventory', return_value={'recordings': {'room0': 'new'}}):
            with self.assertRaisesRegex(ValueError, 'predictions changed'):
                audit.score(args, pool)
        pool.submit.assert_not_called()

    def test_exact_greedy_control_and_shared_affinity(self):
        c = check(1, N=['a1', 'b2'], HG=['a1', 'b3'], GC=[])
        control = deepcopy(c)
        audit.validate(c, control)
        for field in ('votes', 'affinity', 'score', 'rows'):
            other = deepcopy(control)
            other[field]['N'] = None
            with self.assertRaisesRegex(ValueError, 'Different E33 N'):
                audit.validate(c, other)
        with self.assertRaisesRegex(ValueError, 'Different E33 N'):
            audit.validate(c, dict(control, t='other'))
        for pairs in (['a1', 'a2'], ['a1', 'b1']):
            with self.assertRaisesRegex(ValueError, 'assigned twice'):
                audit.validate(dict(c, rows=dict(c['rows'], GC=pairs)), control)
        c['affinity']['HG'][0] = .7
        with self.assertRaisesRegex(ValueError, 'Different affinity'):
            audit.validate(c, control)

    def test_residual_recovery_requires_same_check_and_endpoints(self):
        checks = [check(1, J=['a1', 'b2', 'c3'], O=['a1'], N=['b2', 'c4'],
                        HG=['a1', 'c3'], GC=['b2', 'd4']),
                  check(2, J=[], O=[], N=['c4'], HG=['c4'], GC=['c3'])]
        scored = [dict(scene='drive', check=c['check'], a=a, b=b, old=True, expanded=False,
                       query=5, label='agree', geometry='disjoint' if b == '4' else 'support')
                  for c in audit.previous.union(checks) for a, b, _, _ in c['rows']]
        rows, changes, labels, prior = audit.compare(checks, scored)
        self.assertEqual(changes['NHG'], 1)
        self.assertEqual(changes['HGGC'], 2)
        self.assertEqual([len(c['rows']) for c in labels], [5, 2])
        self.assertEqual([len(c['rows']) for c in prior], [4, 1])
        self.assertEqual(set(labels[0]['rows'][0]), {'a', 'b', 'label', 'geometry'})
        summary = audit.previous.summarize([(rows, changes, labels, {})])['fixed']
        self.assertEqual(summary['N']['ids_per_scene'], 1)
        self.assertEqual(summary['N']['ids_per_check'], 2)
        self.assertEqual(summary['NHG.lost']['geometry'], {'support': 1, 'disjoint': 1})
        self.assertEqual(summary['NHG.added']['geometry'], {'support': 2})
        self.assertEqual(summary['JO.unrecovered']['total'], 1)
        self.assertEqual(summary['HG.recovered']['geometry'], {'support': 1})
        self.assertEqual(summary['GC.recovered']['total'], 0)
        with self.assertRaisesRegex(ValueError, 'Duplicate correspondence'):
            audit.compare(checks, scored + scored[:1])
        with self.assertRaisesRegex(ValueError, 'Unbound'):
            audit.compare(checks[:1], scored)


if __name__ == '__main__':
    unittest.main()

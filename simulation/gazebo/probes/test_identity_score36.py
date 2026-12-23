import unittest
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

import identity_score36 as score


def entity(key, *rows):
    return dict(id=key, since=2, checks=[1, 2], members=[
        dict(frame=f, part=p, robot=f[0]) for f, p in rows])


class IdentityScoreTests(unittest.TestCase):
    def test_member_and_check_provenance(self):
        robots = {'a0': 'a', 'b0': 'b', 'a1': 'a'}
        first = entity('first', ('a0', 'same'), ('b0', 'same'), ('a1', 'same'))
        self.assertEqual(score.validate([first], robots, 2),
                         {('a0', 'same'), ('b0', 'same'), ('a1', 'same')})
        with self.assertRaisesRegex(ValueError, 'Repeated observation'):
            score.validate([first, dict(first, id='second')], robots, 2)
        with self.assertRaisesRegex(ValueError, 'repeated entity'):
            score.validate([first, first], robots, 2)
        with self.assertRaisesRegex(ValueError, 'shared'):
            score.validate([entity('x', ('a0', 'p'), ('a1', 'p'))], robots, 2)
        with self.assertRaisesRegex(ValueError, 'check'):
            score.validate([dict(first, since=3)], robots, 2)
        first['members'][0]['robot'] = 'b'
        with self.assertRaisesRegex(ValueError, 'Unbound part'):
            score.validate([first], robots, 2)

    def test_mixed_id_does_not_hide_neighbour_under_majority(self):
        robots = {'a0': 'a', 'b0': 'b'}
        visible = dict.fromkeys(robots, {'pot1', 'pot2'})
        labels = {('a0', str(i)): 'pot1' for i in range(8)}
        labels.update({('b0', 'x'): 'pot1', ('b0', 'y'): 'pot2'})
        data, examples = score.grade([entity('bad', *labels)], robots, labels, visible)
        self.assertEqual(data['conflicts'], {'pot1 | pot2': 1})
        self.assertEqual(data['identities']['cross_conflict'], 1)
        self.assertEqual(data['identities']['same_frame_conflict'], 1)
        self.assertEqual(data['identities']['repeated_conflict'], 0)
        self.assertEqual(data['coverage']['object']['shared'], 0)
        self.assertEqual(examples[0]['same_frame'], ['b0'])
        self.assertEqual(len(examples[0]['support']), 3)

    def test_unlabeled_and_single_source_evidence_remain_unresolved(self):
        robots = {'a0': 'a', 'b0': 'b'}
        for value in (None, 'class:2'):
            labels = {('a0', 'x'): value, ('b0', 'y'): None}
            result, _ = score.grade([entity('one', *labels)], robots, labels, {})
            self.assertEqual(result['identities']['emitted'], 1)
            self.assertEqual(result['identities']['unresolved'], 1)
            self.assertNotIn('coverage', result)
            self.assertEqual(result['identities']['agree'], 0)

    def test_terminal_coverage_counts_views_not_fragments_and_includes_missing_names(self):
        robots = {f: f[0] for f in ('a0', 'b0', 'a1', 'b1', 'a2', 'b2', 'a3', 'a4')}
        visible = dict.fromkeys(robots, {'can', 'missed', 'architecture/floor'})
        groups = [entity('one', ('a0', 'u'), ('a0', 'extra'), ('a1', 'u'), ('b0', 'v'), ('b1', 'v')),
                  entity('two', ('a1', 'p'), ('a2', 'p'), ('b2', 'q')),
                  entity('three', ('a4', 'r'), ('b2', 's'))]
        labels = dict.fromkeys(score.validate(groups, robots, 2), 'can')
        data, _ = score.grade(groups, robots, labels, visible)
        obs = data['coverage']['object']
        self.assertEqual(obs['jointly_visible'], 2)
        self.assertEqual(obs['visible_views'], 16)
        self.assertEqual(obs['shared_views'], 7)
        self.assertEqual(obs['shared'], 1)
        self.assertEqual(obs['repeated'], 1)
        self.assertEqual(obs['split_views'], 2)
        self.assertEqual(obs['fragmented'], 1)
        self.assertEqual(obs['multiple_pure'], 1)
        self.assertEqual(obs['adjacent'], 4)
        self.assertEqual(obs['adjacent_disjoint'], 1)
        self.assertEqual(obs['after_gap_disjoint'], 1)
        self.assertEqual(data['coverage']['architecture']['jointly_visible'], 1)
        self.assertEqual(data['names']['missed']['shared'], 0)

    def test_project_labels_once_and_reject_reference_or_inventory_drift(self):
        image = np.full((32, 32), 7, np.uint16)
        points = np.array([[x, 6., 1.] for x in range(6, 25)])
        frames = [dict(id='q', depth=np.ones(image.shape), K=np.eye(3),
                       rgb=np.zeros((32, 32, 3)), parts=[dict(id='p', points=points)])]
        args = SimpleNamespace(archives=Path('unused'))
        hashes = {'q': sha256(image.tobytes()).hexdigest()}
        meta = {'maps': sha256(score.old._encode(hashes)).hexdigest()}
        with patch.object(score.old, 'judge_inputs', return_value=({}, lambda f: image, {})), \
                patch.object(score.old, '_read', return_value={'references': {'Office-2': meta}}):
            def read(part):
                return score.references(args, 'Office-2', frames, {}, {('q', part)})
            self.assertEqual(read('p'), ({('q', 'p'): 'class:7'}, {}))
            with self.assertRaisesRegex(ValueError, 'Missing source evidence'):
                read('other')
            image[0, 0] = 8
            with self.assertRaisesRegex(ValueError, 'reference maps'):
                read('p')


if __name__ == '__main__':
    unittest.main()

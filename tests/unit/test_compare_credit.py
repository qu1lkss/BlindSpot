"""Контроль бюджета и фиксации правил для ретроспективного сравнения."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
from uuid import UUID

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import compare_credit as cc
import compare_credit_run as run


class CreditComparisonTest(unittest.TestCase):
    def test_archive_requires_full_expected_study_id(self):
        archive = Mock()
        archive.read.return_value = '{"study": "' + str(UUID(int=2)) + '"}'
        with self.assertRaisesRegex(ValueError, 'идентификатор'):
            run.load_search(archive, None, run.CREDIT)
        # У двух UUID совпадает префикс каталога, но это разные исследования.
        expected = run.study_run('credit', UUID(int=1))
        with self.assertRaisesRegex(ValueError, 'другого исследования'):
            run.load_search(archive, None, expected)
        archive.read.assert_called_once_with('manifest.json')

    def test_first_run_accepts_confirmed_result_and_excludes_insufficient_support(self):
        plan = {k: v for k, v in cc.PLAN.items() if k != 'mode'}
        score = dict(selected=300, reference=1567, effect=.16)
        self.assertTrue(cc.passes(score, plan))
        self.assertFalse(cc.passes(dict(score, effect=.04), plan))
        self.assertFalse(cc.passes(dict(score, selected=49, effect=.9), plan))

    def test_overlap_counts_only_errors_in_each_disjoint_part(self):
        agents = np.array([True, True, True, False, False])
        other = np.array([True, True, False, True, False])
        correct = np.array([True, False, True, False, False])
        self.assertEqual(run.overlap(agents, other, correct), {
            'shared_clients': 2, 'shared_errors': 1,
            'agents_only_clients': 1, 'agents_only_errors': 0,
            'other_only_clients': 1, 'other_only_errors': 1,
        })

    def test_fixed_rules_require_only_features_and_use_f1_values(self):
        features = pa.table({'x': range(200), 'code': [2] * 60 + [1] * 140})
        passport = {'features': features.column_names,
                    'columns': [{'name': 'code', 'categories': [1, 2], 'type': 'integer'},
                                {'name': 'x', 'type': 'integer'}]}
        fixed, pool = cc.fixed_rules(features, passport, budget=2)
        self.assertEqual(fixed['median'], [('x', 'le', 100), ('code', 'eq', 1)])
        self.assertEqual(fixed['lower'][0], ('x', 'le', 50))
        self.assertEqual(fixed['upper'][0], ('x', 'ge', 149))
        self.assertNotIn(('x', 'eq', 100), pool)
        self.assertIn(('code', 'eq', 2), pool)

    def test_random_plans_replay_without_replacement(self):
        pool = [('x', 'eq', n) for n in range(40)]
        a, b = [list(cc.random_rules(pool, 20)) for _ in range(2)]
        self.assertEqual(a, b)
        self.assertEqual(len(a), 20)
        self.assertNotEqual(a[0], a[1])
        self.assertTrue(all(len(set(row)) == len(row) == 18 for row in a))

    def test_effect_is_outside_minus_inside_and_f2_keeps_f1_threshold(self):
        rows = pa.table({'x': range(300)})
        correct = np.arange(300) > 49
        score = cc.measure(rows, correct, ('x', 'le', 99))
        self.assertEqual((score['selected'], score['reference']), (100, 200))
        self.assertEqual(score['effect'], .5)
        self.assertTrue(cc.passes(score))
        self.assertFalse(cc.passes(cc.measure(rows, correct, ('x', 'le', 48))))
        self.assertFalse(cc.passes(cc.measure(rows, correct, ('x', 'ge', 100))))
        self.assertFalse(cc.passes(cc.measure(rows, correct, ('x', 'ge', 400))))

    def test_changed_plan_rejected(self):
        with self.assertRaises(ValueError):
            cc.check_frozen({'seed': 42}, {'seed': 43})

    def test_selection_is_limited_and_ties_use_support(self):
        keys = [('x', 'le', n) for n in range(50, 57)]
        scores = {key: dict(effect=.1, selected=key[-1], reference=200-key[-1]) for key in keys}
        self.assertEqual(cc.top(keys, scores), list(reversed(keys))[:5])

    def test_overlapping_passes_count_each_row_once(self):
        table = pa.table({'x': range(1000)})
        keys = [('x', 'le', 99), ('x', 'le', 149)]
        correct = np.arange(1000) >= 100
        scores = {key: cc.measure(table, correct, key) for key in keys}
        result = cc.summarize(table, correct, keys, scores)
        self.assertEqual((result['passed'], result['covered'], result['errors_inside']), (2, 150, 100))

    def test_pair_roundtrip_keeps_anchor_and_selected_rows(self):
        table = pa.table({'a': range(200), 'b': [1, 0] * 100})
        a = {'feature': 'a', 'op': 'le', 'value': 99.0}
        b = {'feature': 'b', 'op': 'eq', 'value': 1}
        rule = {'op': 'and', 'args': [a, b]}
        key = cc.spec_key({'feature': 'b', 'rule': rule})
        self.assertEqual(key[0], 'b')
        self.assertEqual(cc.as_rule(key), rule)
        self.assertEqual(key, cc.as_key({'op': 'and', 'args': [b, a]}, 'b'))
        self.assertEqual(np.flatnonzero(cc.mask(table, key)).tolist(), list(range(0, 100, 2)))
        with self.assertRaises(ValueError):
            cc.as_key({'op': 'and', 'args': [a]})

    def test_ten_checks_use_their_own_correction(self):
        score = dict(effect=.154, selected=250, reference=2750)
        self.assertTrue(cc.passes(score))
        self.assertFalse(cc.passes(score, dict(cc.PLAN, m=10)))
        keys = [('x', 'ge', i) for i in range(30)]
        self.assertEqual(len(next(cc.random_rules(keys, samples=1, budget=22))), 22)
        self.assertEqual(len(cc.top(keys, dict.fromkeys(keys, score), 10)), 10)

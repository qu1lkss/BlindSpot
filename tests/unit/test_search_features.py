from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from blindspot.search_features import segment_options, starting_feature


class StartingFeatureTest(unittest.TestCase):
    def test_equality_only_for_observed_thresholds_or_categories(self):
        for kind, values, expected_ops in [
                ('number', [0., 1., 2., 3.], ['le', 'ge']),
                ('number', [0., 1., 2., 4., 5., 6., 7.], ['le', 'ge']),
                ('number', [0., 1., 2., 3., 4.], ['le', 'ge', 'eq']),
                ('integer', [0, 1, 2, 3], ['le', 'ge', 'eq']),
                ('boolean', [False, True], ['eq'])]:
            with self.subTest(kind=kind, values=values):
                ops, candidates = segment_options(pa.array(values + [None]), {'type': kind})
                self.assertEqual(ops, expected_ops)
                if 'eq' in ops:
                    self.assertTrue(candidates)
                    self.assertTrue(all(value in values for value in candidates))

    def choose(self, columns, data, method, history=()):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            pq.write_table(pa.table(data), folder / 'f1.parquet')
            passport = {'columns': columns, 'features': [c['name'] for c in columns if c['role'] == 'feature']}
            catalog = {'methods': [dict(id='test', **method)]}
            return starting_feature(folder, passport, catalog, 'test', history)

    def test_new_branch_skips_only_completed_features_for_the_same_method(self):
        columns = [dict(name=name, role='feature', type='integer') for name in ('a', 'b')]
        data = {'a': [1, 2, 3, 4], 'b': [4, 3, 2, 1]}
        method = {'kind': 'segment'}
        measured = dict(partition='F1', status='completed', method='test', feature='a')
        history = [dict(measured, method='other'), dict(measured, status='error')]
        self.assertEqual(self.choose(columns, data, method, history), 'a')
        history.append(measured)
        self.assertEqual(self.choose(columns, data, method, history), 'b')
        history.append(dict(measured, feature='b'))
        self.assertIsNone(self.choose(columns, data, method, history))

    def test_segment_prefers_balanced_groups_and_breaks_ties_in_model_order(self):
        columns = [dict(name='target', role='target', type='integer'),
                   dict(name='rare', role='feature', type='boolean'),
                   dict(name='grade', role='feature', type='string', categories=['a', 'b', 'absent']),
                   dict(name='number', role='feature', type='number')]
        data = {'target': [0, 1] * 4, 'rare': [False] * 7 + [True],
                'grade': ['a', 'b'] * 4, 'number': list(range(8))}
        self.assertEqual(self.choose(columns, data, {'kind': 'segment'}), 'grade')
        data['grade'] = ['a'] * 8
        self.assertEqual(self.choose(columns, data, {'kind': 'segment'}), 'number')

    def test_no_segment_when_all_features_are_constant_or_empty(self):
        columns = [dict(name=name, role='feature', type='number') for name in ('constant', 'empty')]
        data = {'constant': [1.] * 8, 'empty': [None] * 8}
        self.assertIsNone(self.choose(columns, data, {'kind': 'segment'}))

    def test_transformations_respect_passport_limits_and_observed_values(self):
        for kind, parameter, limit in [('missing', 'fraction', 'missing_probability_max'),
                                       ('noise', 'amplitude', 'noise_abs_max')]:
            with self.subTest(kind=kind):
                columns = [dict(name=name, role='feature', type='number', nullable=True, mutable=True,
                                label_condition='Погрешность', mutation={limit: bound})
                           for name, bound in [('too_small', .01), ('sparse', .1), ('full', .1)]]
                data = {'too_small': [0.] * 8, 'sparse': [1.] + [None] * 7, 'full': [2.] * 8}
                method = {'kind': kind, 'parameters': {parameter: .1}, 'ranges': {parameter: [.05, .2]}}
                self.assertEqual(self.choose(columns, data, method), 'full')
                columns[2]['mutable'] = False
                self.assertEqual(self.choose(columns, data, method), 'sparse')

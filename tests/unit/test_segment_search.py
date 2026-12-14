"""Проверки выбора и связывания сегментов без сетевых обращений."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from blindspot.language import build_request, parse_reply
from blindspot.search_round import critic_task
from blindspot.segment_search import single_choices, pair_choices, next_segment, segment_task


def record(name, value, *, effect=.1, op='le'):
    rule = dict(feature=name, op=op, value=value)
    proposal = dict(kind='segment', method='segment', feature=name, rule=rule, parent=None)
    return dict(status='completed', experiment_id='id-' + name, decision_id='d-' + name,
                proposal=proposal, parameters=proposal, result=dict(effect=effect, selected=100, reference=100))


class SegmentTest(unittest.TestCase):
    def setUp(self):
        self.data = pa.table({'a': list(range(200)), 'b': list(range(200)), 'c': [0, 1] * 100,
                              'd': [0, 0, 1, 1] * 50})
        self.columns = {n: dict(name=n, type='integer', role='feature') for n in self.data.column_names}
        self.columns['c']['categories'] = [0, 1]
        self.columns['d']['categories'] = [0, 1]
        self.records = [record('a', 99), record('b', 99), record('c', 0, op='eq')]

    def menu(self, data, name, *, history=(), parent=None, focus=None):
        job = dict(id='s', policy=dict(min_group=10, search_fraction=.6), focus=focus, history=[
            dict(id=r['experiment_id'], study_id='s', method='segment', feature=r['proposal']['feature'],
                 partition='F1', status='completed', summary=json.dumps({'parameters': r['parameters']}))
            for r in history])
        with TemporaryDirectory() as temp:
            pq.write_table(data, Path(temp)/'f1.parquet')
            return segment_task(Path(temp), job, 'segment', name, [r['experiment_id'] for r in history],
                                dict(columns=list(self.columns.values())),
                                dict(methods=[dict(id='segment', kind='segment')]), parent)

    def test_critic_receives_computed_quartiles_including_ties(self):
        data = pa.table({'a': [2]*70 + [4]*60 + [5]*70})
        task = self.menu(data, 'a')
        choice = next(c for c in task['choices'] if c['rule']['op']=='ge' and c['rule']['value']==5)
        review = critic_task({'rule': choice['rule']}, task)
        self.assertEqual(review['f1_thresholds']['a'], {
            'quartiles': {'p25': 2, 'p50': 4, 'p75': 5}, 'matches': ['p75']})
        self.assertEqual(review['support'], {'selected': 70, 'reference': 130})
        self.assertEqual(review['minimum_per_group'], 25)
        tied = self.menu(pa.table({'a': [0]*120 + [1]*80}), 'a')
        chosen = next(c for c in tied['choices'] if c['rule']['op']=='eq' and c['rule']['value']==0)
        review = critic_task({'rule': chosen['rule']}, tied)
        self.assertEqual(review['f1_thresholds']['a']['matches'], ['p25', 'p50'])

    def test_pair_checks_each_selected_term_against_its_own_f1_column(self):
        history = [record('a', 100), record('c', 0, op='eq'), record('d', 1, op='eq')]
        task = self.menu(self.data, 'a', history=history)
        review = critic_task({'rule': task['choices'][0]['rule']}, task)
        self.assertEqual(review['f1_thresholds'], {
            'a': {'quartiles': {'p25': 50, 'p50': 100, 'p75': 149}, 'matches': ['p50']},
            'c': {'observed_category': 0}})
        self.assertEqual(review['support'], {'selected': 51, 'reference': 149})
        with self.assertRaises(ValueError):
            self.menu(self.data, 'a', history=[record('a', 88), history[1]])

    def test_refine_keeps_the_original_tail_and_skips_an_exhausted_one(self):
        for op, value in [('ge', 5), ('le', 2)]:
            parent = dict(record('a', value, op=op), status='rejected', critic_call_id='c',
                          critique={'decision': 'refine', 'feedback': 'Проверь другой порог.'})
            data = pa.table({'a': [0]*30 + [2]*50 + [4]*55 + [5]*65})
            task = self.menu(data, 'a', parent=parent)
            self.assertEqual({c['rule']['op'] for c in task['choices']}, {op})
            self.assertNotIn(value, {c['rule']['value'] for c in task['choices']})
        parent = dict(record('a', 1, op='ge'), status='rejected')
        self.assertEqual(single_choices(pa.array([0]*100+[1]*100), self.columns['a'], 25, parent), [])

    def test_refinement_keeps_only_categories_overrepresented_in_baseline_errors(self):
        from blindspot.segment_search import refinement_options
        descriptor = dict(name='a', type='integer', categories=[1, 2, 3])
        values = pa.array([1]*100 + [2]*100 + [3]*100)
        parent = dict(record('a', 1, op='eq'), status='rejected')
        errors = pa.array([True]*100 + [False]*100 + [True]*90 + [False]*10)
        self.assertEqual(refinement_options(values, descriptor, 25, parent, errors, 10), {'focus': [1]})
        single = pa.array([True]*100 + [False]*200)
        self.assertIsNone(refinement_options(values, descriptor, 25, parent, single, 10))

    def test_focus_on_a_correction_uses_the_new_menu_and_keeps_feedback(self):
        data = pa.table({'a': [0]*30 + [2]*50 + [4]*55 + [5]*65})
        parent = dict(record('a', 5, op='ge'), status='rejected', critic_call_id='c',
                      critique={'decision': 'refine', 'feedback': 'Уточни.'})
        task = self.menu(data, 'a', parent=parent, focus=[0, 1])
        self.assertEqual(task['error_direction'], 'higher')
        self.assertEqual(task['feedback'], 'Уточни.')
        self.assertEqual({c['rule']['value'] for c in task['choices']}, {2, 4})
        self.assertEqual(critic_task({'rule': task['choices'][0]['rule']}, task)['error_direction'], 'higher')

    def test_categories_include_rare_supported_groups_and_exclude_tiny_ones(self):
        col = pa.array([0] * 100 + [1] * 50 + [2] * 49 + [None])
        choices = single_choices(col, dict(name='cat', type='integer', categories=[0, 1, 2]), 50)
        self.assertEqual({r['rule']['value']: r['selected'] for r in choices}, {0: 100, 1: 50})
        self.assertFalse(single_choices(pa.array([1]*120), self.columns['a'], 20))

    def test_skip_duplicate_and_unsupported_intersections(self):
        rules = [r['parameters']['rule'] for r in self.records]
        self.assertFalse(pair_choices(self.data, rules[:2], 50))
        self.assertFalse(pair_choices(self.data, rules[::2], 51))
        [choice] = pair_choices(self.data, rules[::2], 50)
        self.assertEqual((choice['selected'], choice['reference']), (50, 150))
        self.assertEqual(choice['rule']['op'], 'and')

    def test_planner_uses_distinct_features_and_prioritizes_measured_signal(self):
        self.records[2]['result']['effect'] = .3
        step = next_segment(self.data, self.columns, self.records, set(), 50, 8)
        self.assertEqual(step['feature'], 'c')
        self.assertEqual(step['segment_ids'][0], 'id-c')
        self.assertEqual(len(step['segment_ids']), 2)
        again = next_segment(self.data, self.columns, self.records, {'c'}, 50, 8)
        self.assertEqual(again['feature'], 'd')
        self.assertFalse(again['segment_ids'])

    def test_equivalent_pair_with_an_alias_is_not_repeated(self):
        # a и b размечают одних и тех же людей. Сочетание c с a уже измерено.
        rules = [r['parameters']['rule'] for r in self.records]
        pair = dict(status='completed', proposal={'feature': 'c', 'rule': {'op': 'and', 'args': rules[::2]}},
                    parameters={'rule': {'op': 'and', 'args': rules[::2]}})
        step = next_segment(self.data, self.columns, [*self.records, pair], {'d'}, 50, 8)
        self.assertIsNone(step)

    def test_pair_cannot_use_foreign_unfinished_or_holdout_measurements(self):
        job = dict(id='s', policy={'min_group': 50}, history=[
            dict(id=k, study_id='s', method='segment', partition='F1', status='completed')
            for k in ('id-a', 'id-c')])
        passport = dict(columns=list(self.columns.values()))
        catalog = dict(methods=[dict(id='segment', kind='segment')])
        for change in (dict(study_id='other'), dict(partition='F2'), dict(method='other'), dict(status='error')):
            altered = {**job, 'history': [job['history'][0], {**job['history'][1], **change}]}
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, 'опыты F1'):
                segment_task(None, altered, 'segment', 'a', ['id-a', 'id-c'], passport, catalog)

    def test_menu_rejects_fake_ids_extra_fields_and_bool_index(self):
        context = {'feature':'a', 'method':'segment',
                   'fragments':[{'id':'passport:a'}, {'id':'method:segment','text':'{"kind":"segment"}'}]}
        task = {'choices': [dict(choice=i, **c) for i, c in
                            enumerate(single_choices(self.data['a'], self.columns['a'], 50), 1)]}
        _, schema = build_request('researcher', context, task)
        for change in ({'choice': True}, {'choice': -1}, {'choice': 999}, {'choice': 1.2},
                       {'rule': {}}, {'sources':['fake']}):
            with self.assertRaises(ValueError):
                parse_reply('researcher', json.dumps(dict({'choice':1, 'reason':'ок'}, **change)),
                            context, task, schema)

    def test_size_buffer_uses_only_search_fraction_and_filters_tiny_pairs(self):
        from blindspot.segment_search import planning_minimum
        minimum = planning_minimum(50, .6, 4500)
        self.assertGreater(minimum, 75)
        self.assertLessEqual(minimum, 112)
        self.assertEqual(planning_minimum(50, .6, 160), 75)
        groups = pa.array([1]*60 + [2]*561 + [0]*3879)
        options = single_choices(groups, dict(name='q', type='integer', categories=[0, 1, 2]), minimum)
        self.assertEqual({r['rule']['value'] for r in options}, {0, 2})
        rules = [r['parameters']['rule'] for r in self.records]
        self.assertFalse(pair_choices(self.data, rules[::2], minimum))

    def test_signal_guides_both_tails_and_categories_without_credit_specific_names(self):
        from blindspot.segment_search import feature_signal
        for low_errors, expected in [(True, 'le'), (False, 'ge')]:
            errors = pa.array([(x < 100) == low_errors for x in range(200)])
            opts = single_choices(self.data['a'], self.columns['a'], 45)
            strength, indices = feature_signal(self.data['a'], errors, opts, 50)
            self.assertGreater(strength, 0)
            self.assertTrue(indices)
            self.assertEqual({opts[i]['rule']['op'] for i in indices}, {expected})
        opts = single_choices(self.data['d'], self.columns['d'], 50)
        errors = pa.array([False, False, True, True]*50)
        strength, indices = feature_signal(self.data['d'], errors, opts, 50)
        self.assertEqual([opts[i]['rule']['value'] for i in indices], [1])
        self.assertEqual(feature_signal(self.data['d'], pa.array([False]*200), opts, 50), (0, []))

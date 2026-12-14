"""Проверки поиска разных ошибок по опубликованным измерениям F1."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from blindspot.candidates import ranked
from blindspot.segment_search import next_segment, segment_task
from blindspot.search_round import critic_task


def segment(name, effect, op='eq', value=1):
    spec = dict(kind='segment', feature=name, rule=dict(feature=name, op=op, value=value), parameters={})
    return dict(status='completed', experiment_id=name, parameters=spec, proposal=spec,
                result=dict(effect=effect, selected=100, reference=200))


class CoverageTest(unittest.TestCase):
    def test_weak_diluted_options_do_not_displace_a_clear_group(self):
        from blindspot.segment_search import single_choices
        values = pa.array([float(i) for i in range(400)])
        data = pa.table({'a': values})
        columns = {'a': dict(name='a', type='number')}
        errors = pa.array([i < 100 for i in range(400)])
        step = next_segment(data, columns, [], set(), 25, 12, errors=errors, min_group=10, threshold=.05)
        menu = single_choices(values, columns['a'], 25)
        self.assertEqual([menu[i]['selected'] for i in step['focus']], [100])

    def test_symmetric_tails_outrank_noise_even_when_mean_ranks_are_equal(self):
        data = pa.table({'a': [float(i) for i in range(400)],
                         'b': [float(i) for i in range(400)]})
        # Зависимость на b симметрична. У a есть лишь небольшой перекос.
        data = data.set_column(0, 'a', pa.array([float((i * 17 + 19) % 400) for i in range(400)]))
        columns = {n: dict(name=n, type='number') for n in data.column_names}
        errors = pa.array([i < 100 or i >= 300 for i in range(400)])
        step = next_segment(data, columns, [], set(), 25, 12, errors=errors, min_group=10, threshold=.05)
        self.assertEqual(step['feature'], 'b')
        from blindspot.segment_search import single_choices
        choices = single_choices(data['b'], columns['b'], 25)
        self.assertEqual({(choices[i]['rule']['op'], choices[i]['selected']) for i in step['focus']},
                         {('le', 100), ('ge', 100)})

    def test_a_copied_feature_cannot_consume_another_single_step(self):
        data = pa.table({'first': [1]*100+[0]*200, 'copy': [1]*100+[0]*200,
                         'other': [0,1]*150})
        columns = {n: dict(name=n, type='integer', categories=[0,1]) for n in data.column_names}
        records = [segment('first', .01)]
        step = next_segment(data, columns, records, set(), 25, 12,
                            errors=pa.array([True]*60+[False]*240), min_group=10, threshold=.05)
        self.assertEqual(step['feature'], 'other')

    def test_discrete_peak_in_the_middle_can_be_the_first_choice(self):
        values = pa.array([0]*100+[1]*200+[2]*100)
        data = pa.table({'x': values})
        columns = {'x': dict(name='x', type='integer')}
        errors = pa.array([False]*100+[True]*200+[False]*100)
        step = next_segment(data, columns, [], set(), 25, 12, errors=errors, min_group=10, threshold=.05)
        from blindspot.segment_search import single_choices
        rule = single_choices(values, columns['x'], 25)[step['focus'][0]]['rule']
        self.assertEqual(rule, dict(feature='x', op='eq', value=1))

    def test_search_can_pair_two_weaker_features_to_reach_remaining_mistakes(self):
        data = pa.table({'a': [1]*100+[0]*200,
                         'b': [1]*50+[0]*50+[1]*50+[0]*150,
                         'c': [0]*50+[1]*50+[0]*25+[1]*50+[0]*125})
        records = [segment('a', .26), segment('b', .04), segment('c', .03)]
        errors = pa.array([True]*30+[False]*95+[True]*20+[False]*155)
        step = next_segment(data, {}, records, set(), 20, 12, errors=errors, min_group=10, threshold=.05)
        self.assertEqual(step['segment_ids'], ['b', 'c'])
        # Вне первой группы ошибок больше нет. Доступны обычные уточнения.
        errors = pa.array([True]*30+[False]*270)
        fallback = next_segment(data, {}, records, set(), 20, 12, errors=errors, min_group=10, threshold=.05)
        self.assertEqual(fallback['feature'], 'a')

    def test_preview_and_freeze_use_the_same_verified_f1_errors(self):
        from blindspot import confirmation
        from blindspot.storage import StudyStore, StudyError, digest
        import shutil
        with TemporaryDirectory() as temp:
            store = StudyStore(Path(temp))
            store.initialize()
            inputs = Path(temp) / 'inputs'
            shutil.copytree('examples/binary', inputs)
            policy = json.loads((inputs / 'policy.json').read_text())
            policy['max_candidates'] = 2
            (inputs / 'policy.json').write_text(json.dumps(policy))
            study = store.create(inputs, {p.name: digest(p) for p in inputs.iterdir()}, 'upload')['id']
            root = store.versions / study
            (root / 'search-work').mkdir(exist_ok=True)
            (root / 'search').mkdir(exist_ok=True)
            with store.connection(write=True) as db:
                db.execute("UPDATE research SET stage='поиск' WHERE id=?", (study,))
                db.execute("INSERT INTO preparation VALUES (?,?)", (study, '{}'))
                # Пересекаются ошибки A и B, но не сами наборы строк.
                for name, effect, mask in [('A', .35, [1,1,0,0,0,0]), ('B', .25, [1,0,0,1,0,0]),
                                           ('C', .12, [0,0,1,0,0,1])]:
                    path = root / 'search' / (name + '.parquet')
                    table = pa.table({'selected': [bool(v) for v in mask], 'truth': [1,1,1,0,0,0],
                                      'baseline': [0]*6, 'prediction': [0]*6})
                    pq.write_table(table, path)
                    record = segment(name, effect)
                    record['result'].update(sha256=digest(path), rows=6)
                    db.execute("INSERT INTO search_receipt VALUES (?,?,?)", (study, name, json.dumps(record)))
                    db.execute("""INSERT INTO artifact(research_id,id,path,kind,access,sha256,ready)
                                  VALUES (?,?,?,'search_predictions','controller',?,1)""",
                               (study, name, str(path.relative_to(root)), digest(path)))
            detail = store.detail(study)
            self.assertEqual(detail['candidates'], ['A','C'])
            saved = path.read_bytes()
            path.write_bytes(b'damaged')
            with self.assertRaises(StudyError):
                confirmation.freeze(store, study, detail['revision'], 'bad')
            path.write_bytes(saved)
            frozen = confirmation.freeze(store, study, detail['revision'], 'freeze')
            self.assertEqual([r['id'] for r in frozen['plan']['candidates']], ['A','C'])
            self.assertEqual(frozen['plan']['m'], 2)
            self.assertIsNone(frozen['opened'])
            path.write_bytes(b'no recalculation after freeze')
            self.assertEqual(store.detail(study)['candidates'], ['A','C'])

    def test_new_feature_targets_residual_errors_instead_of_an_alias(self):
        # В первой сотне 80 ошибок. За её пределами ещё 20, все у fresh.
        # Почти совпадающий признак остаётся кандидатом. Полная копия проверяется отдельно.
        data = pa.table({'first': [1]*100+[0]*200, 'alias': [1]*99+[0]*201,
                         'fresh': [0]*100+[1]*100+[0]*100})
        errors = pa.array([True]*80+[False]*20+[True]*20+[False]*180)
        columns = {n: dict(name=n, type='integer', categories=[0, 1]) for n in data.column_names}
        records = [segment('first', .7)]
        def choose():
            return next_segment(data, columns, records, set(), 25, 12,
                                errors=errors, min_group=10, threshold=.05)
        step = choose()
        self.assertEqual(step['feature'], 'fresh')
        self.assertEqual(step['focus'], [1])
        records[0]['result']['effect'] = .05
        self.assertEqual(choose()['feature'], 'alias')
        records[0]['status'] = 'rejected'
        self.assertEqual(choose()['feature'], 'alias')

    def test_both_agents_get_only_counts_of_rows_outside_strong_f1_rules(self):
        data = pa.table({'a': [1]*100+[0]*200, 'b': [1]*150+[0]*150})
        passport = dict(columns=[dict(name=n, role='feature', type='integer', categories=[1, 0])
                                 for n in data.column_names])
        def item(study, partition, name, value, status='completed'):
            r = segment(name, .2, value=value)
            return dict(id=name, study_id=study, method='m', partition=partition, status=status,
                        summary=json.dumps(dict(parameters=r['parameters'], effect=.2)))
        history = [item('s', 'F1', 'a', 1), item('foreign', 'F1', 'a', 0),
                   item('s', 'F2', 'a', 0), item('s', 'F1', 'a', 0, 'rejected')]
        job = dict(id='s', history=history, policy=dict(min_group=10, search_fraction=.6, threshold=.05))
        with TemporaryDirectory() as temp:
            pq.write_table(data, Path(temp)/'f1.parquet')
            task = segment_task(Path(temp), job, 'm', 'b', [], passport,
                                {'methods': [dict(id='m', kind='segment')]})
        self.assertEqual({c['rule']['value']: c.get('outside_previous') for c in task['choices']},
                         {1: 50, 0: 150})
        first = task['choices'][0]
        self.assertEqual(first['rule']['value'], 0)
        self.assertEqual(critic_task({'rule': first['rule']}, task)['outside_previous'], 150)
        self.assertNotIn('foreign', json.dumps(task))

    def test_exploration_does_not_replace_global_error_guidance(self):
        data = pa.table({'first': [1]*100+[0]*200, 'second': [1,0]*150,
                         'risk': [1]*90+[0]*210, 'fresh': [0]*100+[1]*100+[0]*100})
        errors = pa.array([True]*80+[False]*20+[True]*20+[False]*180)
        columns = {n: dict(name=n, type='integer', categories=[0, 1]) for n in data.column_names}
        records = [segment('first', .7), segment('second', .02)]
        step = next_segment(data, columns, records, set(), 25, 12,
                            errors=errors, min_group=10, threshold=.05)
        self.assertEqual(step['feature'], 'risk')

    def test_strongest_kept_and_an_error_duplicate_yields_to_new_errors(self):
        records = [segment('A', .24), segment('B', .2), segment('C', .18), segment('D', .1)]
        # A и B имеют общие ошибки, C добавляет одну, D добавляет две.
        masks = {'A': 0b00111, 'B': 0b00011, 'C': 0b01010, 'D': 0b110000}
        for order in [records, list(reversed(records))]:
            result = ranked(order, 3, error_masks=masks, threshold=.05)
            self.assertEqual([r['experiment_id'] for r in result], ['A', 'C', 'D'])
        self.assertEqual([r['experiment_id'] for r in ranked(records, 3)], ['A', 'B', 'C'])

    def test_no_loss_of_strong_rules_for_below_threshold_or_redundant_alternative(self):
        for effect, other in [(.05, 0b100), (.2, 0b001), (-.1, 0b100)]:
            records = [segment('A', .35), segment('B', .25), segment('C', effect)]
            actual = ranked(records, 2, threshold=.05,
                            error_masks={'A': 0b011, 'B': 0b001, 'C': other})
            self.assertEqual([r['experiment_id'] for r in actual], ['A', 'B'])

    def test_distinct_errors_are_never_sacrificed_for_a_larger_group(self):
        records = [segment('A', .2), segment('B', .18), segment('C', .16)]
        masks = {'A': 0b1, 'B': 0b10, 'C': 0b111100}
        self.assertEqual(ranked(records, 2, threshold=.05, error_masks=masks), records[:2])
        self.assertEqual(ranked(records, 0, threshold=.05, error_masks=masks), [])

    def test_weaker_groups_cannot_push_out_a_more_specific_high_drop(self):
        records = [segment('A', .3), segment('B', .2), segment('C', .11), segment('D', .06)]
        # C покрывает обе ошибки B, но само показывает гораздо меньшее падение.
        masks = {'A': 0b001, 'B': 0b011, 'C': 0b111, 'D': 0b1000}
        self.assertEqual(ranked(records, 3, threshold=.05, error_masks=masks), records[:3])

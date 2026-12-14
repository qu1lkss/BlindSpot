"""Регрессии выбора пар, учёта опытов и рекомендаций Критика на F1."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from blindspot import language, search_queue
from blindspot.exports import journal
from blindspot.search_round import critic_task
from blindspot.segment_search import next_segment, segment_task
import test_automatic_search as pipeline


def measured(feature, effect):
    rule = dict(op='eq', feature=feature, value=1)
    spec = dict(feature=feature, method='m', kind='segment', rule=rule, parent=None)
    return dict(experiment_id=feature, status='completed', decision_id='d'+feature, proposal=spec,
                parameters=spec, result=dict(effect=effect, selected=400, reference=400))


def combination(one, two, *, rejected=False):
    terms = [x['parameters']['rule'] for x in (one, two)]
    spec = dict(one['parameters'], rule=dict(op='and', args=terms))
    if rejected:
        return dict(status='rejected', proposal=spec, decision_id='reject')
    return dict(experiment_id='pair', status='completed', decision_id='pair', proposal=spec,
                parameters=spec, result=dict(effect=.14, selected=200, reference=600))


class GuidedSearch(unittest.TestCase):
    def setUp(self):
        self.data = pa.table({name: [(i >> j) & 1 for i in range(800)] for j,name in enumerate('abcd')})
        self.columns = {n: dict(name=n, role='feature', type='integer', categories=[0,1]) for n in 'abcd'}
        self.a, self.b, self.c, self.d = [measured(n,s) for n,s in zip('abcd', [.19,.16,.12,-.03])]

    def menu(self, records, ids, strategy='segments-v8'):
        history = [dict(id=r['experiment_id'], study_id='s', method='m', feature=r['proposal']['feature'],
                        partition='F1', status='completed',
                        summary=json.dumps(dict(r['result'], parameters=r['parameters']))) for r in records]
        job = dict(id='s', strategy=strategy, policy=dict(min_group=50, threshold=.05, search_fraction=.6),
                   history=history)
        with TemporaryDirectory() as tmp:
            pq.write_table(self.data, Path(tmp)/'f1.parquet')
            return segment_task(Path(tmp), job, 'm', ids[0], ids, dict(columns=list(self.columns.values())),
                                dict(methods=[dict(kind='segment',id='m')]))

    def test_first_strong_pair_cannot_be_displaced_by_an_alternative(self):
        records = [self.a, self.b, self.d]
        menu = self.menu(records, ['a','b','d'])
        self.assertEqual([x['rule'] for x in menu['choices']], [combination(self.a, self.b)['parameters']['rule']])
        self.assertIsNotNone(language.local_reply('researcher', menu))
        self.assertGreater(len(self.menu(records, ['a','b','d'], 'segments-v7')['choices']), 1)

    def test_alternate_turn_is_open_and_coverage_alone_cannot_veto_a_nested_pair(self):
        records = [self.a, self.b, self.c, combination(self.a,self.b)]
        menu = self.menu(records, ['c','a','b'])
        self.assertGreater(len(menu['choices']), 1)
        self.assertIsNone(language.local_reply('researcher', menu))
        self.assertEqual(menu['operands'][0]['effect_f1'], .12)
        self.assertTrue(all('effect_f1' not in term for term in menu['operands'] if term['value']==0))
        choice = next(x for x in menu['choices'] if x['rule']==combination(self.c,self.a)['proposal']['rule'])
        self.assertEqual(choice['outside_previous'], 0)
        task = critic_task(dict(rule=choice['rule'],sources=['method:m']),menu)
        self.assertNotIn('coverage_tradeoff',task['risks'])
        self.assertEqual(language.local_reply('critic',task)['decision'], 'accept')

    def test_weak_second_term_cannot_force_a_pair(self):
        menu = self.menu([self.a,self.d], ['a','d'])
        self.assertGreater(len(menu['choices']), 1)
        self.assertIsNone(language.local_reply('researcher', menu))

    def test_localization_prefers_two_supported_terms_to_a_weaker_unused_feature(self):
        # Две сильные пары уже проверены. У d есть эффект, но он слабее,
        # чем у каждого из ещё не пересекавшихся между собой условий b и c.
        records = [self.a,self.b,self.c,measured('d',.055),
                   combination(self.a,self.b), combination(self.a,self.c)]
        step = next_segment(self.data, self.columns, records, set(), 98, 12,
                            threshold=.05, strategy='segments-v8')
        self.assertEqual(set(step['segment_ids'][:2]), {'b','c'})

    def test_refined_choice_cannot_be_disconnected_from_the_critic(self):
        task = dict(strategy='segments-v8', parent='p', critic_message='c', required_source='experiment:e',
                    refine_choice=0, choices=[dict(choice=1)])
        for malformed in (0, True, 2):
            with self.assertRaises(ValueError):
                language.local_reply('researcher', dict(task,refine_choice=malformed))

    def test_localization_skips_pair_that_would_be_rejected_as_a_near_copy(self):
        # Пересечение a и b отличается от a только на одной строке из 400.
        data = self.data.set_column(1,'b',pa.array([0,1,1,0] + self.data['a'].to_pylist()[4:]))
        step = next_segment(data, self.columns, [self.a,self.b,self.c], set(), 98, 8,
                            threshold=.05, strategy='segments-v8')
        self.assertEqual(set(step['segment_ids'][:2]), {'a','c'})

    def test_rejection_does_not_exhaust_only_pair_slot_or_repeat_rejected_pair(self):
        records = [self.a, self.b, self.c, combination(self.a,self.b,rejected=True)]
        step = next_segment(self.data, self.columns, records, set(), 98, 4,
                            threshold=.05, strategy='segments-v8')
        self.assertEqual(set(step['segment_ids'][:2]), {'a','c'})

    def test_remaining_budget_can_test_new_pairs_when_singles_run_out(self):
        records = [self.a, self.b, self.c,self.d, combination(self.a,self.b)]
        step = next_segment(self.data, self.columns, records, set(), 98, 7,
                            threshold=.05, strategy='segments-v8')
        self.assertTrue(step['segment_ids'])
        self.assertNotEqual(set(step['segment_ids'][:2]), {'a','b'})


class GuidedSystem(unittest.TestCase):
    def test_new_search_preserves_strategy_and_replays_exact_refinement(self):
        t = pipeline.AutomaticSearchTest()
        self.addCleanup(t.doCleanups)
        t.strategy = 'segments-v8'
        t.review = 'refine'
        t.prepare(calls=50,experiments=26)
        original = t.generate

        def answer(request, deadline):
            result = original(request,deadline)
            task = request['prompt']['task']
            if request['role']=='result_critic':
                result['content'] = json.dumps(dict(action='refine_'+str(len(task['alternatives']))))
            if request['role']=='researcher':
                option = task['choices'][-1]
                field = 'pair' if 'operands' in task else 'choice'
                result['content'] = json.dumps({field:option[field], 'reason':'Проверка условия.'})
            return result

        t.generate = answer
        detail = t.cycle()
        self.assertEqual(detail['search_job']['status'],'завершена')
        log = journal(t.store,t.study)
        calls = log['model_calls']
        self.assertFalse(any(c['role']=='researcher' and c['prompt']['task'].get('previous_rule') for c in calls))
        reviews = [c for c in calls if c['role']=='result_critic']
        self.assertTrue(reviews)
        for review in reviews:
            move, = [c for c in log['local_actions'] if c['role']=='researcher'
                     and c['response']['critic_message']==review['id']]
            self.assertEqual(move['response']['rule'], review['prompt']['task']['alternatives'][-1]['rule'])
        search_queue.enqueue(t.store, t.study, detail['revision'], 'continue',strategy='segments-v7')
        with t.store.connection() as db:
            self.assertEqual(search_queue.strategy_for(db,t.study),'segments-v8')

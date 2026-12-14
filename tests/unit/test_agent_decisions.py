"""Контроль поведения сегментного поиска, включая журналы и границу диспетчера."""
import csv
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import test_automatic_search as pipeline
from blindspot import language, model_budget, search_queue
from blindspot.exports import journal
from blindspot.segment_search import segment_task
from blindspot.search_round import critic_task


class AgentDecisions(unittest.TestCase):
    def menu(self, data, feature, prior=(), pairs=(), focus=None):
        columns = [dict(name=n, type='integer', role='feature') for n in data.column_names]
        history = [dict(id=name, study_id='s', method='segment', feature=name, partition='F1',
                        status='completed', summary=json.dumps(dict(effect=.10, selected=200, reference=200,
                            parameters=dict(kind='segment',rule=dict(feature=name,op='le',value=val)))))
                   for name,val in prior]
        job = dict(id='s', strategy='segments-v7', policy=dict(min_group=10,threshold=.05,search_fraction=.6),
                   focus=focus,history=history)
        with tempfile.TemporaryDirectory() as d:
            pq.write_table(data,Path(d)/'f1.parquet')
            return segment_task(Path(d),job,'segment',feature,list(pairs),dict(columns=columns),
                                dict(methods=[dict(kind='segment',id='segment')]))

    def test_equal_masks_collapse_but_equal_size_different_groups_stay(self):
        menu = self.menu(pa.table({'x':[0]*200+[1]*200}),'x')
        self.assertEqual(len(menu['choices']),2)
        self.assertTrue(all(c['selected']==200 for c in menu['choices']))

    def test_duplicate_of_different_column_not_retested(self):
        data = pa.table({'x':range(400),'y':range(400)})
        menu = self.menu(data,'x',[('y',200)])
        self.assertFalse(any(c['rule']['op']=='le' and c['rule']['value']==200 for c in menu['choices']))

    def test_known_redundancy_removed_before_spending_on_research(self):
        x = list(range(400))
        y = x.copy()
        y[199],y[399] = y[399],y[199]
        menu = self.menu(pa.table({'x':x,'y':y}),'x',[('y',200)])
        rule = dict(op='le',feature='x',value=200)
        self.assertNotIn(rule,[v['rule'] for v in menu['choices']])
        # Если других вариантов нет, обе роли могут отработать локально и записать причину отказа.
        menu = self.menu(pa.table({'x':x,'y':y}),'x',[('y',200)],focus=[1])
        self.assertIsNotNone(language.local_reply('researcher',menu))
        task = critic_task(dict(rule=rule), menu)
        self.assertEqual(task['nearest']['changed_rows'],2)
        self.assertEqual(task['nearest']['effect'],.10)
        self.assertIn('near_duplicate',task['risks'])
        task['proposal']['sources'] = ['method:segment','passport:x']
        review = language.local_reply('critic',task)
        self.assertEqual(review['decision'],'reject')
        self.assertIn('2',review['reason'])

    def test_nearly_equal_groups_with_two_small_differences_do_not_go_to_model(self):
        x = list(range(400))
        y = x.copy()
        y[185:200],y[385:400] = y[385:400],y[185:200]
        data = pa.table({'x':x,'y':y})
        rule = dict(op='le',feature='x',value=200)
        menu = self.menu(data,'x',[('y',200)])
        self.assertNotIn(rule,[c['rule'] for c in menu['choices']])
        only = self.menu(data,'x',[('y',200)],focus=[1])
        task = critic_task(dict(rule=rule,sources=['passport:x']),only)
        response = language.local_reply('critic',task)
        self.assertEqual(response['decision'],'reject')
        self.assertIn('15',response['reason'])
        self.assertNotIn('30 строк F1 при минимуме 10',response['reason'])

    def test_critic_contested_hypothesis_can_be_rejected_and_needs_real_reason(self):
        x = list(range(800))
        y = x.copy()
        y[370:400],y[770:800] = y[770:800],y[370:400]
        menu = self.menu(pa.table({'x':x,'y':y}),'x',[('y',400)])
        rule = dict(op='le',feature='x',value=400)
        request = critic_task(dict(rule=rule,sources=['passport:x']),menu)
        self.assertIsNone(language.local_reply('critic',request))
        ctx = dict(fragments=[{'id':'passport:x'}])
        _, schema = language.build_request('critic',ctx,request)
        def parse(answer):
            return language.parse_reply('critic',json.dumps(answer),ctx,request,schema)
        verdict = parse(dict(action='reject_near_duplicate'))
        self.assertEqual(verdict['decision'],'reject')
        self.assertIn('30',verdict['reason'])
        self.assertIn('60',verdict['reason'])
        self.assertEqual(verdict['sources'],['passport:x'])
        self.assertIn('60',parse(dict(action='refine_near_duplicate'))['feedback'])
        only_reverse = {**menu,'choices':[c for c in menu['choices']
                        if c['rule']==rule or c['rule']['op']=='ge']}
        reverse = critic_task(request['proposal'],only_reverse)
        _,strict = language.build_request('critic',ctx,reverse)
        self.assertNotIn('refine_near_duplicate',strict['properties']['action']['enum'])
        for bad in (dict(action='reject_weak_parent'),dict(action='reject'),
                    dict(action='reject_near_duplicate',feedback='Уточните порог.')):
            with self.assertRaises(ValueError):
                parse(bad)
        request['proposal']['parent']='already-refined'
        _,schema = language.build_request('critic',ctx,request)
        with self.assertRaises(ValueError):
            parse(dict(action='refine_near_duplicate'))

    def test_review_can_only_recommend_an_existing_direction_with_its_measurements(self):
        task = dict(strategy='segments-v7',effect=.08,threshold=.05,selected=250,reference=150,
                    alternatives=[dict(rule=dict(op='le',feature='a',value=12),selected=100,reference=300)])
        ctx = dict(fragments=[])
        _,schema = language.build_request('result_critic',ctx,task)
        def review(action):
            return language.parse_reply('result_critic',json.dumps(dict(action=action)),ctx,task,schema)
        self.assertEqual(review('stop')['decision'],'stop')
        result = review('refine_1')
        self.assertEqual(result['decision'],'refine')
        for number in ('8','5','250','150','12','100'):
            self.assertIn(number,result['feedback'])
        with self.assertRaises(ValueError):
            review('refine_2')

    def test_researcher_composes_new_pair_and_cannot_invent_operands(self):
        data = pa.table({'a':range(400),'b':[i%20 for i in range(400)]})
        menu = self.menu(data,'a',[('a',200),('b',10)],['a','b'])
        self.assertGreater(len(menu['choices']),1)
        old = [200,10]
        other = next(c for c in menu['choices'] if [v['value'] for v in c['rule']['args']]!=old)
        context = dict(method='segment',feature='a',fragments=[dict(id=i) for i in
            ['method:segment','passport:a','passport:b','experiment:a','experiment:b']])
        prompt, schema = language.build_request('researcher',context,menu)
        self.assertIn('operands',prompt['task'])
        reply = dict(pair=f"{other['left']}+{other['right']}",reason='Проверка двух границ.')
        self.assertIn(reply['pair'],schema['properties'].get('pair',{}).get('enum',[]))
        result = language.parse_reply('researcher',json.dumps(reply),context,menu,schema)
        self.assertEqual(result['rule'],other['rule'])
        for bad in (0,True,999,'3+4','1+1','1+999'):
            with self.assertRaises(ValueError):
                language.parse_reply('researcher',json.dumps(dict(reply,pair=bad)),context,menu,schema)


class SystemSearch(unittest.TestCase):
    def harness(self, single=False):
        t = pipeline.AutomaticSearchTest()
        self.addCleanup(t.doCleanups)
        t.strategy = 'segments-v7'
        if single:
            temp = tempfile.TemporaryDirectory()
            self.addCleanup(temp.cleanup)
            bundle = Path(temp.name)/'inputs'
            shutil.copytree(t.fixture,bundle)
            path = bundle/'data.csv'
            with path.open() as f:
                header,*rows = csv.reader(f)
            for i,row in enumerate(rows):
                row[2:] = [str(int(i%2==0))]+['0']*9
                # Ошибки сосредоточены в одной из двух групп. Направление поиска однозначно.
                row[1] = '0' if i%4==0 else row[2]
            with path.open('w') as f:
                csv.writer(f).writerows([header]+rows)
            t.fixture = bundle
        t.prepare(calls=50,experiments=26)
        return t

    def test_one_real_option_spends_nothing_and_is_auditable(self):
        t = self.harness(single=True)
        detail = t.cycle()
        self.assertEqual(detail['search_job']['status'],'завершена')
        self.assertEqual(len(detail['search']),1)
        self.assertEqual(detail['search'][0]['status'],'completed')
        self.assertEqual(detail['model_budget']['calls_used'],0)
        log = journal(t.store,t.study)
        self.assertEqual(log['model_calls'],[])
        self.assertEqual([a['role'] for a in log['local_actions']],['researcher','critic'])
        self.assertEqual({a['decision_id'] for a in log['local_actions']},{detail['search'][0]['decision_id']})

    def test_substituted_local_reply_is_not_published(self):
        t = self.harness(single=True)
        save = model_budget.record_local
        def replace(store, study, body):
            return save(store,study,{**body,'response':{**body['response'],'reason':'Подмена'}})
        with patch.object(model_budget,'record_local',replace):
            t.cycle()
        self.assertEqual(journal(t.store,t.study).get('local_actions',[]),[])
        self.assertEqual(t.store.detail(t.study)['search'],[])

    def test_new_study_uses_current_strategy_resumption_keeps_saved_version(self):
        t = self.harness()
        search_queue.finish(t.store,t.study,t.job['id'],'ошибка','Сбой')
        search_queue.enqueue(t.store,t.study,t.store.detail(t.study)['revision'],'resume',strategy='segments-v6')
        t.job = search_queue.claim(t.store)
        with t.store.connection() as db:
            self.assertEqual(search_queue.strategy_for(db,t.study),'segments-v7')
        self.assertEqual(t.store.detail(t.study)['model_budget']['calls_used'],0)

    def test_search_pays_only_for_real_choices_or_contentious_reviews(self):
        t = self.harness()
        t.review = 'refine'
        original = t.generate
        def answer(request, deadline):
            result = original(request,deadline)
            task = request['prompt']['task']
            if request['role']=='researcher' and 'operands' in task:
                option = task['choices'][-1]
                result['content'] = json.dumps(dict(pair=option['pair'],reason='Новая пара.'))
            return result
        t.generate = answer
        detail = t.cycle()
        self.assertEqual(detail['search_job']['status'],'завершена',detail['search_job'])
        log = journal(t.store,t.study)
        self.assertGreater(len(log.get('local_actions',[])),0)
        self.assertEqual(len(log['model_calls']),detail['model_budget']['calls_used'])
        self.assertTrue(any('operands' in e['prompt']['task'] for e in log['model_calls']))
        for event in log['model_calls']:
            task = event['prompt']['task']
            if event['role']=='critic':
                self.assertTrue(task['risks'])
            if event['role']=='researcher':
                self.assertGreater(len(task['choices']),1)
            if event['role']=='result_critic':
                self.assertIn('effect',task)
                self.assertIn('threshold',task)
            self.assertNotIn('row_id',json.dumps(task))
        self.assertTrue(any(r.get('parameters',{}).get('rule',{}).get('op')=='and' for r in detail['search']))
        with t.store.connection() as db:
            self.assertEqual(db.execute('SELECT COUNT(*) FROM model_call').fetchone()[0],len(t.calls))

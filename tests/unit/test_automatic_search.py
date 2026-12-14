"""Очередь, бюджет и вычисления F1 настоящие. Docker и ответы AI Studio имитируются."""
import json
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

from blindspot import baseline, cloud_context, model_budget, search_agents, search_queue
from blindspot import confirmation, versions
from blindspot.conclusion import conclusion_html
from blindspot.exports import journal, package, replay
from blindspot.baseline_compute import compute_baseline
from blindspot.isolation import search_spec
from blindspot.language import closing_transaction
from blindspot.search_results import publish
from blindspot.storage import StudyError, StudyStore, digest
from blindspot.versions import prepare_version

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'scripts'))
import dispatch_jobs
import model_api
from cloud_dispatcher import CloudRound


class AutomaticSearchTest(unittest.TestCase):
    # Архивные сценарии и воспроизведение экспериментов v6 используют исходный протокол.
    strategy = 'segments-v6'
    fixture = 'examples/binary'
    review = 'stop'
    verdict = 'accept'
    uri = 'gpt://fixture/yandexgpt-5.1'

    def prepare(self, calls=10, money=100, experiments=11, retries=0):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.store = store = StudyStore(Path(tmp.name))
        store.initialize()
        inputs = Path(tmp.name) / 'incoming'
        shutil.copytree(self.fixture, inputs)
        policy = json.loads((inputs / 'policy.json').read_text())
        policy.update(paid=True, money_limit=money, search_experiments=experiments,
                      language=dict(model_uri=self.uri, model_version='test', max_calls=calls, retries=retries,
                                    input_rub_per_1k=.2, output_rub_per_1k=.3))
        (inputs / 'policy.json').write_text(json.dumps(policy))
        self.prepare_bundle(inputs, lambda _: dict(valid=True, errors=[]))

    def prepare_bundle(self, inputs, validate):
        store = self.store
        self.study = study = store.create(inputs, {p.name: digest(p) for p in inputs.iterdir()}, 'upload')['id']
        store.validate(study, 0, 'check', validate)
        ready = prepare_version(store, study, 1, 'prepare')
        baseline.start(store, study, ready['revision'], 'base')
        self.start_search(study)

    def start_search(self, study):
        self.study = study
        store = self.store
        task = baseline.claim(store)
        self.assertEqual(task['research_id'], study)
        root = store.versions / study
        self.folder, self.work = root / 'prepared/search', root / 'search-work'
        baseline.publish(store, study, task['id'], compute_baseline(self.folder, self.work/(task['id']+'.parquet')))
        search_queue.enqueue(store, study, store.detail(study)['revision'], 'click', strategy=self.strategy)
        self.job = search_queue.claim(store)
        self.calls = []

    def finish_f2(self):
        current = self.cycle()
        confirmation.freeze(self.store, self.study, current['revision'], 'freeze')
        revision = self.store.detail(self.study)['revision']
        result = confirmation.confirm(self.store, self.study, revision, 'confirm')
        self.assertIsNotNone(result['opened'])
        self.assertEqual(result['results'][0]['measurements']['rows'], 400)
        return self.store.detail(self.study)

    def test_overnight_user_wait_before_search_and_after_freeze_does_not_spend_time(self):
        self.prepare(calls=2)
        # Сдвигаем только базовый опыт. Поиск должен получить своё время и на стороне исполнителя.
        with self.store.connection(write=True) as db:
            db.execute("UPDATE experiment SET started=started-36000,finished=finished-36000 WHERE kind='baseline'")
        state = self.cycle()
        self.assertEqual(len(state['search']), 1)
        plan = confirmation.freeze(self.store, self.study, state['revision'], 'freeze')
        saved = self.store.detail(self.study)
        self.assertFalse(saved['can_repeat'])
        with patch('blindspot.confirmation.time.time', return_value=self.job['deadline'] + 36000):
            result = confirmation.confirm(self.store, self.study, saved['revision'], 'confirm')
        self.assertEqual(result['sha256'], plan['sha256'])
        self.assertEqual(result['results'][0]['measurements']['rows'], 400)
        self.assertAlmostEqual(result['results'][0]['spec']['deadline'] - result['opened'], 600)
        self.assertEqual(self.store.detail(self.study)['model_budget'], state['model_budget'])

    def test_recover_only_unopened_budget_skip_without_search_or_plan_changes(self):
        from restore_unopened_plan import restore
        self.prepare(calls=2)
        current = self.cycle()
        frozen = confirmation.freeze(self.store, self.study, current['revision'], 'freeze')
        sid = self.study
        with self.store.connection(write=True) as db:
            skipped = [confirmation.stopped(c, 'не проверено по бюджету', 'Исчерпан бюджет подтверждения.')
                       for c in frozen['plan']['candidates']]
            confirmation.save_results(db, sid, skipped)
            db.execute("UPDATE experiment SET started=started-36000,finished=finished-36000 WHERE kind='baseline'")
        rev = self.store.detail(sid)['revision']
        with self.assertRaises(StudyError):
            restore(self.store, sid, rev, 'wrong')
        with self.store.connection(write=True) as db:
            db.execute("UPDATE confirmation SET opened=1 WHERE research_id=?", (sid,))
        with self.assertRaises(StudyError):
            restore(self.store, sid, rev, frozen['sha256'])
        with self.store.connection(write=True) as db:
            db.execute("UPDATE confirmation SET opened=NULL WHERE research_id=?", (sid,))
            confirmation.save_results(db, sid, [{**skipped[0], 'measurements': {'rows': 400}}])
        with self.assertRaises(StudyError):
            restore(self.store, sid, rev + 1, frozen['sha256'])
        with self.store.connection(write=True) as db:
            confirmation.save_results(db, sid, skipped)
        rev = self.store.detail(sid)['revision']
        restore(self.store, sid, rev, frozen['sha256'])
        ready = self.store.detail(sid)
        self.assertEqual(ready['stage'], 'план зафиксирован')
        self.assertEqual(ready['confirmation'], frozen)
        self.assertEqual(ready['model_budget'], current['model_budget'])
        self.assertEqual(ready['search'], current['search'])
        checked = confirmation.confirm(self.store, sid, ready['revision'], 'fresh')
        self.assertEqual(checked['results'][0]['measurements']['rows'], 400)
        self.assertEqual(checked['sha256'], frozen['sha256'])
        with self.assertRaises(StudyError):
            restore(self.store, sid, self.store.detail(sid)['revision'], frozen['sha256'])
        with self.assertRaises(StudyError):
            confirmation.confirm(self.store, sid, self.store.detail(sid)['revision'], 'again')

    def test_repeat_with_same_split_fresh_search_and_exploratory_f2(self):
        self.prepare(calls=2)
        first = self.finish_f2()
        original = first['id']
        self.assertTrue(first['can_repeat'])
        old = self.store.versions / original
        saved = journal(self.store, original)
        previous = first
        for _ in range(2):
            args = self.store, previous['id'], previous['revision'], 'repeat'
            created = versions.repeat_study(*args)
            self.assertEqual(created, versions.repeat_study(*args))
            child = created['id']
            new = self.store.versions / child
            self.assertNotEqual(child, previous['id'])
            for path in ['inputs/policy.json', 'inputs/model.onnx', 'prepared/search/f1.parquet',
                         'prepared/confirmation/f2.parquet', 'prepared/split.json']:
                self.assertEqual(digest(old / path), digest(new / path))
                self.assertFalse((old / path).samefile(new / path))
            self.assertEqual(json.loads((new / 'prepared/manifest.json').read_text())['research_id'], child)
            self.assertEqual(list((new / 'search-work').iterdir()), [])
            detail = self.store.detail(child)
            self.assertEqual(detail['repeat_of'], previous['id'])
            self.assertEqual(detail['baseline']['status'], 'очередь')
            self.assertEqual(detail['model_budget']['calls_used'], 0)
            self.assertEqual(detail['search'], [])
            self.assertIsNone(detail['confirmation'])
            self.assertIsNone(detail['search_job'])
            self.start_search(child)
            previous = self.finish_f2()
            self.assertEqual(previous['confirmation']['plan']['mode'], 'exploratory')
            self.assertIn(previous['confirmation']['results'][0]['status'], ('порог пройден', 'порог не пройден'))
            self.assertIn('Повторная проверка', conclusion_html(previous))
            self.assertEqual(journal(self.store, child)['repeat_of'], detail['repeat_of'])
            self.assertEqual(self.store.detail(original), first)
            self.assertEqual(journal(self.store, original), saved)
        with self.store.connection() as db:
            self.assertEqual(db.execute('SELECT DISTINCT research_id FROM disclosed_row').fetchall()[0][0], original)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM disclosed_row').fetchone()[0], 400)
        incoming = self.store.directory / 'incoming'
        shutil.copytree(old / 'inputs', incoming)
        other = self.store.create(incoming, {p.name: digest(p) for p in incoming.iterdir()}, 'new-upload')['id']
        self.store.validate(other, 0, 'validation', lambda _: dict(valid=True, errors=[]))
        with self.assertRaisesRegex(StudyError, 'раскрывалась'):
            prepare_version(self.store, other, 1, 'prepare')

    def test_repeat_refuses_changed_artifacts_and_stale_or_running_source(self):
        self.prepare(calls=2)
        with self.assertRaises(StudyError):
            versions.repeat_study(self.store, self.study, self.store.detail(self.study)['revision'], 'running')
        original = self.finish_f2()
        with self.assertRaises(StudyError):
            versions.repeat_study(self.store, self.study, original['revision'] - 1, 'stale')
        (self.store.versions / self.study / 'prepared/confirmation/f2.parquet').write_bytes(b'changed')
        with self.assertRaisesRegex(StudyError, 'контрольная сумма'):
            versions.repeat_study(self.store, self.study, original['revision'], 'broken')
        self.assertEqual(len(self.store.list_studies()), 1)
        self.assertIsNone(baseline.claim(self.store))

    def test_repeat_fails_closed_if_the_regulation_is_corrupt(self):
        self.prepare(calls=2)
        original = self.finish_f2()
        (self.store.versions / self.study / 'inputs/policy.json').write_text('broken')
        with self.assertRaisesRegex(StudyError, 'контрольная сумма'):
            versions.repeat_study(self.store, self.study, original['revision'], 'corrupt-policy')
        self.assertIsNone(baseline.claim(self.store))

    def test_repeat_permission_does_not_apply_to_another_originating_study(self):
        self.prepare(calls=2)
        original = self.finish_f2()
        root = self.store.versions / original['id']
        source = json.loads((root/'inputs/passport.json').read_text())['provenance']['data']
        ids = json.loads((root/'prepared/split.json').read_text())['f2_ids']
        with self.store.connection() as db:
            with self.assertRaisesRegex(StudyError, 'раскрывалась'):
                confirmation.verify_fresh_rows(db, source, ids, repeat_root='unrelated')

    def generate(self, request, deadline):
        role = request['role']
        task = request['prompt']['task']
        feature = request['prompt']['context']['feature']
        self.calls.append((role, feature))
        sources = ['method:segment', 'passport:' + feature]
        if role == 'critic' and task.get('risks'):
            decision = self.verdict
            if decision == 'refine' and (not task['alternatives'] or task['proposal'].get('parent')
                                         or task['proposal']['rule']['op']=='and'):
                decision = 'reject'
            answer = dict(action=decision+'_'+task['risks'][0])
        elif role == 'result_critic' and task.get('strategy') in ('segments-v7','segments-v8'):
            answer = dict(action='stop' if self.review=='stop' else 'refine_1')
        elif role == 'researcher' and 'choices' in task:
            answer = dict(choice=1, reason='Проверить группу с достаточной поддержкой.')
        elif role == 'researcher' and 'previous_rule' in task:
            answer = dict(value=task['candidates'][0], reason='Уточнить порог.')
        elif role == 'researcher':
            answer = dict(method='segment', kind='segment', feature=feature,
                          rule=dict(op=task['operators'][0], feature=feature, value=task['candidates'][0]),
                          parameters={}, sources=sources, reason='Первое допустимое условие.', label_condition='',
                          parent=task['parent'], critic_message=task['critic_message'])
        elif role == 'critic':
            answer = dict(decision=self.verdict, reason='Проверка.', feedback='Проверить на F1.', sources=sources)
        else:
            self.assertEqual(role, 'result_critic')
            answer = dict(decision=self.review, feedback='Проверка результата.')
        return dict(model_uri=self.uri, model_version='test', input_tokens=12, output_tokens=5,
                    content=json.dumps(answer))

    def launch(self, study, project, *, action, task, deadline, extra):
        self.assertEqual((study, action, task, deadline), (self.study, 'agents', self.job['id'], self.job['deadline']))
        job = {**search_spec(self.store, study), **extra, 'task_id': task}
        plan = cloud_context.prepare(self.store, study, extra)
        bridge = CloudRound(plan, self, lambda op, body: getattr(model_budget, op)(self.store, study, body), task)

        def request(model, call_id, role, context, payload, deadline):
            return bridge.generate(dict(type='model_request', id=call_id, role=role, deadline=deadline,
                                        sources=[f['id'] for f in context['fragments']],
                                        critic_message=payload.get('critic_message')), deadline)

        mounts = {'/input': self.folder, '/index': self.work}
        with patch.object(search_agents, 'Path', mounts.__getitem__), patch.object(search_agents, 'check_search_input'), \
                patch.object(search_agents.DispatcherModel, 'request', request):
            result = bridge.outcome(search_agents.run_agents(job))
        if result.get('decision_id'):
            return publish(self.store, study, result['decision_id'])
        return result

    def cycle(self):
        def controller(project, action, study, task, *, body):
            self.assertEqual(action, 'next-search')
            return search_queue.next_round(self.store, study, task, body)

        with patch.object(dispatch_jobs, 'launch', self.launch), patch.object(dispatch_jobs, 'command', controller):
            result = dispatch_jobs.execute('test', self.job)
        search_queue.finish(self.store, self.study, self.job['id'], result['status'], result['reason'])
        detail = self.store.detail(self.study)
        self.assertIsNone(detail['confirmation'])
        self.assertEqual(detail['model_budget']['calls_used'], len(self.calls))
        self.assertIsNone(search_queue.claim(self.store))
        return detail

    def test_each_role_receives_the_limit_reserved_by_the_controller(self):
        from blindspot.input_schema import LanguagePolicy
        self.prepare(calls=5)
        root = self.store.versions / self.study
        original = confirmation.load_policy(root)
        language = LanguagePolicy.model_validate(original['language']).model_dump()
        profile = dict(paid=True, money_limit=100, language={**language, 'max_tokens': 8192},
                       output_limits={self.study: 8192})
        (self.store.directory / 'profile.json').write_text(json.dumps(profile))
        generate = self.generate

        def respond(request, deadline):
            self.assertEqual(request['max_output_tokens'], 8192)
            return {**generate(request, deadline), 'output_tokens': 5000}

        with patch.dict('os.environ', BLINDSPOT_PROFILES=str(self.store.directory)), \
                patch.object(self, 'generate', respond):
            detail = self.cycle()
        self.assertEqual([role for role, _ in self.calls],
                         ['researcher', 'critic', 'result_critic', 'researcher', 'critic'])
        self.assertEqual(detail['search_job']['status'], 'завершена')
        self.assertEqual(confirmation.load_policy(root), original)
        self.assertEqual([c['max_output_tokens'] for c in journal(self.store, self.study)['model_calls']], [8192] * 5)

    def test_one_click_uses_last_two_calls_for_a_fourth_feature(self):
        self.prepare()
        detail = self.cycle()
        self.assertEqual(detail['search_job']['status'], 'завершена', detail['search_job'])
        self.assertEqual(len(self.calls), 10)
        self.assertEqual([r['status'] for r in detail['search']], ['completed'] * 4)
        self.assertEqual(len({r['proposal']['feature'] for r in detail['search']}), 4)
        self.assertEqual(detail['stage'], 'поиск')
        self.assertEqual(detail['agent_model']['max_calls'], 10)
        search_queue.enqueue(self.store, self.study, detail['revision'], 'another-click')
        self.job = search_queue.claim(self.store)
        self.assertEqual(len(self.cycle()['search']), 4)
        self.assertEqual(len(self.calls), 10)

    def test_broad_cycle_runs_intersections_and_keeps_evidence(self):
        self.prepare(calls=16)
        detail = self.finish_f2()
        self.assertEqual(detail['search_job']['status'], 'завершена')
        self.assertEqual(len(self.calls), 16)
        records = detail['search']
        self.assertEqual(len(records), 8)
        pairs = [r for r in records if r['parameters']['rule']['op'] == 'and']
        self.assertEqual(len(pairs), 2)
        self.assertEqual(len({r['proposal']['feature'] for r in records}), 6)
        self.assertTrue(all(r['status'] == 'completed' for r in records))
        self.assertEqual(len(detail['confirmation']['results']), 8)
        published = {'experiment:' + r['experiment_id']: r for r in records}
        for pair in pairs:
            proposal = pair['proposal']
            previous = [published[s] for s in proposal['sources'] if s.startswith('experiment:')]
            self.assertEqual(len(previous), 2)
            self.assertCountEqual(proposal['rule']['args'], [r['parameters']['rule'] for r in previous])
            self.assertEqual(len({arg['feature'] for arg in proposal['rule']['args']}), 2)
            self.assertGreaterEqual(pair['result']['selected'], 50)
            self.assertLess(pair['result']['selected'], min(r['result']['selected'] for r in previous))
            for arg in proposal['rule']['args']:
                self.assertIn('passport:' + arg['feature'], proposal['sources'])
        log = journal(self.store, self.study)['model_calls']
        for call in log:
            task = call['prompt']['task']
            self.assertNotIn('F2', json.dumps(task))
            if call['role'] == 'researcher':
                self.assertTrue(task['choices'])
                self.assertEqual(call['response']['rule'], task['choices'][0]['rule'])
                self.assertIn('selected', task['choices'][0])
            elif call['role'] == 'critic':
                rule = task['proposal']['rule']
                for term in rule.get('args', [rule]):
                    evidence = task['f1_thresholds'][term['feature']]
                    if 'quartiles' in evidence:
                        self.assertTrue(evidence['matches'])
                        for key in evidence['matches']:
                            self.assertEqual(evidence['quartiles'][key], term['value'])
                    else:
                        self.assertEqual(evidence['observed_category'], term['value'])
        archive = self.work / 'search.zip'
        archive.write_bytes(package(self.store, self.study))
        replay_dir = self.work / 'replay'
        replay_dir.mkdir()
        check = replay(archive, replay_dir, pairs[0]['experiment_id'])
        self.assertEqual(check['model_calls'], 0)
        self.assertEqual(check['effect_difference'], 0)

    def test_broad_review_is_deferred_until_new_features_and_pairs_are_exhausted(self):
        self.prepare(calls=48, experiments=26)
        self.review = 'refine'
        detail = self.cycle()
        self.assertEqual(detail['search_job']['status'], 'завершена')
        records = detail['search']
        first = next(i for i, r in enumerate(records) if r['proposal']['parent'])
        self.assertEqual(first, 16)  # 10 исходных признаков и 6 пересечений
        roots = {r['decision_id']: r for r in records[:first]}
        for record in records[first:]:
            proposal = record['proposal']
            parent = roots[proposal['parent']]
            self.assertGreater(parent['result']['effect'], 0)
            self.assertNotEqual(parent['proposal']['rule']['op'], 'and')
            self.assertIn('experiment:' + parent['experiment_id'], proposal['sources'])
            self.assertNotEqual(proposal['rule'], parent['proposal']['rule'])
            self.assertEqual(record['status'], 'completed')

    def test_broad_correction_is_bounded_and_preserves_feedback(self):
        self.prepare(calls=16)
        original = self.generate

        def respond(request, deadline):
            self.verdict = 'refine' if len(self.calls) == 1 else 'accept'
            response = original(request, deadline)
            task = request['prompt']['task']
            if request['role'] == 'researcher' and task.get('links'):
                response['content'] = json.dumps(dict(choice=len(task['choices']), reason='Другой вариант.'))
            return response

        with patch.object(self, 'generate', respond):
            detail = self.cycle()
        records = detail['search']
        self.assertEqual(detail['search_job']['status'], 'завершена')
        self.assertEqual(records[0]['status'], 'rejected')
        correction = next(r for r in records if r['proposal']['parent'] == records[0]['decision_id'])
        self.assertEqual(correction['proposal']['critic_message'], records[0]['critic_call_id'])
        self.assertNotEqual(correction['proposal']['rule'], records[0]['proposal']['rule'])
        for call in journal(self.store, self.study)['model_calls']:
            if call['role'] != 'researcher':
                continue
            task = call['prompt']['task']
            for choice in task['choices']:
                self.assertGreaterEqual(min(choice['selected'], choice['reference']), 50)
            if task.get('links'):
                self.assertEqual(call['response']['rule'], task['choices'][-1]['rule'])
                for fragment in call['prompt']['context']['fragments']:
                    self.assertNotIn('origin', fragment)
                    if fragment['kind'] == 'experiment':
                        self.assertNotIn('parameters', json.loads(fragment['text']))

    def test_sixth_bad_reply_skips_feature_without_losing_the_prior_result(self):
        self.prepare(calls=8)
        self.review = 'refine'
        generate = self.generate

        def responses(request, deadline):
            self.verdict = 'refine' if len(self.calls) == 4 else 'accept'
            reply = generate(request, deadline)
            if len(self.calls) == 6:
                proposal = json.loads(reply['content'])
                proposal['sources'] = ['unknown-private-value']
                reply['content'] = json.dumps(proposal)
            return reply

        with patch.object(self, 'generate', responses):
            detail = self.cycle()
        self.assertEqual(detail['search_job']['status'], 'завершена', detail['search_job'])
        self.assertEqual(len(self.calls), 8)
        self.assertEqual([r['status'] for r in detail['search']], ['completed', 'rejected', 'completed'])
        self.assertEqual([r['proposal']['feature'] for r in detail['search']],
                         [self.calls[i][1] for i in (0, 3, 6)])
        self.assertNotIn(self.calls[5][1], [self.calls[0][1], self.calls[6][1]])
        log = journal(self.store, self.study)['model_calls']
        self.assertEqual(log[5]['status'], 'error')
        self.assertNotIn('response', log[5])
        self.assertNotIn('unknown-private-value', log[5]['reason'])
        self.assertIn('источник', log[5]['reason'])
        self.assertEqual(detail['model_budget']['accounted_microrub'], 8 * 3900)

    def test_critic_gets_permitted_f1_thresholds_for_original_and_refinement(self):
        self.prepare(calls=5)
        self.review = 'refine'
        self.cycle()
        calls = journal(self.store, self.study)['model_calls']
        for i in (1, 4):
            task = calls[i]['prompt']['task']
            self.assertEqual(task.get('allowed_f1_values'), calls[i-1]['prompt']['task']['candidates'])
            self.assertIn(task['proposal']['rule']['value'], task['allowed_f1_values'])

    def test_bad_critic_or_review_never_reopens_the_same_branch(self):
        for bad_call in (2, 3):
            with self.subTest(bad_call=bad_call):
                self.prepare(calls=bad_call + 2)
                generate = self.generate

                def responses(request, deadline):
                    reply = generate(request, deadline)
                    if len(self.calls) == bad_call:
                        reply['content'] = 'not JSON'
                    return reply

                with patch.object(self, 'generate', responses):
                    detail = self.cycle()
                self.assertEqual(detail['search_job']['status'], 'завершена', detail['search_job'])
                self.assertEqual(len(self.calls), bad_call + 2)
                self.assertNotEqual(self.calls[0][1], self.calls[-1][1])
                self.assertEqual(len(detail['search']), bad_call - 1)

    def test_consecutive_malformed_replies_pause_instead_of_draining_budget(self):
        self.prepare()
        generate = self.generate

        def invalid(request, deadline):
            return {**generate(request, deadline), 'content': '{}'}

        with patch.object(self, 'generate', invalid):
            detail = self.cycle()
        self.assertEqual(detail['search_job']['status'], 'ошибка')
        self.assertEqual(len(self.calls), 2)
        self.assertNotEqual(self.calls[0][1], self.calls[1][1])
        self.assertEqual(detail['search'], [])
        self.assertEqual(detail['baseline']['search_used'], 1)

    def test_truncated_review_preserves_experiment_and_moves_on(self):
        self.prepare(calls=5)
        generate = self.generate

        def truncate_review(request, deadline):
            reply = generate(request, deadline)
            if request['role'] != 'result_critic':
                return reply
            return model_api.chat_result({
                'model': self.uri, 'usage': {'prompt_tokens': 12, 'completion_tokens': 768, 'total_tokens': 780},
                'choices': [{'finish_reason': 'length', 'message': {'role': 'assistant', 'content': reply['content']}}],
            }, {'model_uri': self.uri, 'model_version': 'test', 'context_tokens': 32768, 'max_tokens': 768})

        with patch.object(self, 'generate', truncate_review):
            detail = self.cycle()
        self.assertEqual(detail['search_job']['status'], 'завершена', detail['search_job'])
        self.assertEqual(len(detail['search']), 2)
        self.assertNotEqual(self.calls[2][1], self.calls[3][1])
        self.assertEqual(len(self.calls), 5)
        event = journal(self.store, self.study)['model_calls'][2]
        self.assertEqual(event['error_code'], 'output_limit')
        self.assertEqual(event['accounted_microrub'], 232800)
        self.assertNotIn('response', event)
        self.assertEqual(event['experiment_id'], detail['search'][0]['experiment_id'])

    def test_resume_next_day_uses_remaining_time_and_calls(self):
        self.prepare(calls=6)
        generate = self.generate
        with patch.object(self, 'generate', lambda *args: {**generate(*args), 'content': 'broken'}):
            paused = self.cycle()
        self.assertEqual(paused['search_job']['status'], 'ошибка')
        with self.store.connection(write=True) as db:
            db.execute("UPDATE search_job SET created=created-86400,finished=finished-86400,deadline=deadline-86400")
        with closing_transaction(self.work / 'search.sqlite3') as db:
            db.execute("UPDATE run SET deadline=deadline-86400")
        search_queue.enqueue(self.store, self.study, paused['revision'], 'resume')
        self.job = search_queue.claim(self.store)
        self.assertLess(self.job['deadline'], paused['search_job']['deadline'] + 1)
        done = self.cycle()
        self.assertEqual(done['search_job']['status'], 'завершена', done['search_job'])
        self.assertEqual(len(self.calls), 6)
        self.assertTrue(done['search'])

    def test_no_automatic_retry_after_uncertain_charge(self):
        self.prepare(calls=6, retries=2)
        generate = self.generate

        def interrupted(request, deadline):
            generate(request, deadline)
            raise TimeoutError('Тайм-аут.')

        with patch.object(self, 'generate', interrupted):
            paused = self.cycle()
        self.assertEqual(paused['search_job']['status'], 'ошибка')
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(journal(self.store, self.study)['model_calls'][0]['billing'], 'upper_bound')

    def test_last_slot_is_not_spent_on_an_unreviewable_retry(self):
        self.prepare(calls=2, retries=1)
        generate = self.generate
        with patch.object(self, 'generate', lambda *args: {**generate(*args), 'content': 'broken'}):
            done = self.cycle()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(done['search_job']['status'], 'завершена')

    def test_resume_after_critic_timeout_does_not_rebuy_researcher(self):
        self.prepare(calls=6)
        generate = self.generate

        def interrupted(request, deadline):
            answer = generate(request, deadline)
            if request['role'] == 'critic':
                raise TimeoutError('Тайм-аут.')
            return answer

        with patch.object(self, 'generate', interrupted):
            paused = self.cycle()
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(paused['search_job']['status'], 'ошибка')
        search_queue.enqueue(self.store, self.study, paused['revision'], 'resume')
        self.job = search_queue.claim(self.store)
        done = self.cycle()
        self.assertTrue(done['search'])
        self.assertNotEqual(self.calls[0], self.calls[2])
        events = journal(self.store, self.study)['model_calls']
        self.assertEqual(len({c['request_sha256'] for c in events}), len(events))

    def test_resume_after_old_full_length_review_does_not_buy_it_twice(self):
        self.prepare(calls=6)
        generate = self.generate

        def old_reply(request, deadline):
            reply = generate(request, deadline)
            if request['role'] == 'result_critic':
                reply.pop('content')
                raise model_api.ProviderResponseError(
                    'Модель не завершила ответ или отклонила запрос.', {**reply, 'output_tokens': 768})
            return reply

        with patch.object(self, 'generate', old_reply):
            paused = self.cycle()
        self.assertEqual(paused['search_job']['status'], 'ошибка')
        self.assertIn('Результат проверки сохранён', paused['search_job']['reason'])
        self.assertEqual(len(self.calls), 3)
        search_queue.enqueue(self.store, self.study, paused['revision'], 'continue')
        self.job = search_queue.claim(self.store)
        detail = self.cycle()
        self.assertEqual(self.calls[3][0], 'researcher')
        self.assertNotEqual(self.calls[3][1], self.calls[2][1])
        self.assertEqual(detail['search'][0], paused['search'][0])
        self.assertEqual(len(detail['search']), 2)

    def test_unverified_model_is_not_a_recoverable_format_error(self):
        self.prepare()
        generate = self.generate

        def unverified(request, deadline):
            return {**generate(request, deadline), 'model_version': 'other', 'content': '{}'}

        with patch.object(self, 'generate', unverified):
            detail = self.cycle()
        self.assertEqual(detail['search_job']['status'], 'ошибка')
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(detail['search'], [])
        self.assertEqual(journal(self.store, self.study)['model_calls'][0]['billing'], 'upper_bound')

    def test_resume_moves_past_failed_critic_and_researcher_in_same_study(self):
        self.prepare(calls=5)
        generate = self.generate

        def bad_replies(request, deadline):
            reply = generate(request, deadline)
            if len(self.calls) in (2, 3):
                reply['content'] = 'broken'
            return reply

        with patch.object(self, 'generate', bad_replies):
            paused = self.cycle()
        self.assertEqual(paused['search_job']['status'], 'ошибка')
        self.assertEqual(len(self.calls), 3)
        # One call uses the old ledger format which recorded only a safe reason.
        with self.store.connection(write=True) as db:
            records = model_budget.events(db, self.study)
            self.assertEqual(records[1].get('error_code'), 'invalid_reply')
            self.assertEqual(records[2].get('error_code'), 'invalid_reply')
            old = records[1]
            old.pop('error_code')
            old['reason'] = 'Модель вернула некорректный JSON.'
            db.execute("UPDATE model_call SET record=? WHERE id=?", (json.dumps(old), old['id']))
        search_queue.enqueue(self.store, self.study, paused['revision'], 'resume')
        self.job = search_queue.claim(self.store)
        detail = self.cycle()
        self.assertEqual(detail['model_budget']['calls_used'], 5)
        self.assertEqual(len(detail['search']), 1)
        self.assertNotIn(detail['search'][0]['proposal']['feature'], {self.calls[0][1], self.calls[2][1]})

    def test_invalid_reply_still_uses_a_call_and_cannot_spend_the_last_one(self):
        self.prepare(calls=2)
        generate = self.generate

        def invalid(request, deadline):
            return {**generate(request, deadline), 'content': '{"feature": "private-value"}'}

        with patch.object(self, 'generate', invalid):
            detail = self.cycle()
        self.assertEqual(len(self.calls), 1)
        self.assertEqual(detail['search'], [])
        call = journal(self.store, self.study)['model_calls'][0]
        self.assertNotIn('private-value', call['reason'])
        self.assertIn('method', call['reason'])
        self.assertEqual(detail['model_budget']['accounted_microrub'], 3900)

    def test_one_refinement_then_use_last_pair_for_another_feature(self):
        self.review = 'refine'
        self.prepare(calls=7)
        first, second, third = self.cycle()['search']
        self.assertEqual(second['proposal']['parent'], first['decision_id'])
        self.assertIsNone(third['proposal']['parent'])
        self.assertNotEqual(first['proposal']['feature'], third['proposal']['feature'])
        self.assertEqual(len(self.calls), 7)

    def test_rejections_do_not_repeat_or_count_as_completed(self):
        self.verdict = 'reject'
        self.prepare(calls=5)
        detail = self.cycle()
        self.assertEqual(len({r['proposal']['feature'] for r in detail['search']}), 2)
        self.assertEqual(detail['baseline']['search_used'], 1)
        self.assertEqual(len(self.calls), 4)

    def test_experiment_limit_includes_baseline(self):
        self.prepare(experiments=2)
        self.assertIn('опыт', self.cycle()['search_job']['reason'])
        self.assertEqual(len(self.calls), 2)

    def test_no_new_step_if_user_stops_after_publication(self):
        self.prepare()
        launch = self.launch

        def stop_after_publication(*args, **kwargs):
            record = launch(*args, **kwargs)
            revision = self.store.detail(self.study)['revision']
            search_queue.stop(self.store, self.study, revision, 'stop')
            return record

        with patch.object(self, 'launch', stop_after_publication):
            detail = self.cycle()
        self.assertEqual(detail['search_job']['status'], 'остановлена')
        self.assertEqual(len(detail['search']), 1)
        self.assertEqual(len(self.calls), 2)

    def test_deadline_is_shared_across_steps(self):
        self.prepare()
        with patch.object(dispatch_jobs, 'time', side_effect=[0, self.job['deadline']]):
            job = self.cycle()['search_job']
        self.assertIn('срок', job['reason'])
        self.assertEqual(len(self.calls), 2)

    def test_budget_checked_again_after_settlement(self):
        # Резерв 6.784 ₽, каждый условный вызов обходится в 0.0039 ₽.
        self.prepare(money=6.790)
        detail = self.cycle()
        self.assertEqual(detail['search_job']['status'], 'завершена')
        self.assertIn('бюджет', detail['search_job']['reason'])
        self.assertEqual(len(self.calls), 2)

    def test_no_worker_when_money_cannot_cover_reservation(self):
        self.prepare(money=1)
        self.assertIn('бюджет', self.cycle()['search_job']['reason'])
        self.assertEqual(self.calls, [])

    def test_no_researcher_if_even_minimum_charge_would_block_the_critic(self):
        self.prepare(money=6.784)
        detail = self.cycle()
        self.assertEqual(self.calls, [])
        self.assertEqual(detail['search_job']['status'], 'завершена')
        self.assertIn('бюджет', detail['search_job']['reason'])

    def test_no_more_eligible_features(self):
        self.prepare()
        with patch('blindspot.search_features.starting_feature', return_value=None):
            job = self.cycle()['search_job']
        self.assertEqual(job['status'], 'завершена')
        self.assertIn('признаков', job['reason'])
        self.assertEqual(self.calls, [])

    def test_transport_error_stops_without_retrying_the_whole_cycle(self):
        self.prepare()
        with patch.object(self, 'generate', side_effect=TimeoutError('Тайм-аут.')) as api:
            with patch.object(dispatch_jobs, 'launch', self.launch), patch.object(
                    dispatch_jobs, 'command', return_value={'context': {'method': 'segment',
                        'feature': 'x0', 'query': 'F1'}}):
                result = dispatch_jobs.execute('test', self.job)
        self.assertEqual(result['status'], 'ошибка')
        self.assertIn('Тайм-аут', result['reason'])
        self.assertEqual(api.call_count, 1)

    def test_stop_before_next_step_prevents_late_work(self):
        self.prepare()
        search_queue.stop(self.store, self.study, self.store.detail(self.study)['revision'], 'stop')
        self.assertEqual(self.cycle()['search_job']['status'], 'остановлена')
        self.assertEqual(self.calls, [])

    def test_repeat_can_change_only_confirmation_slots_and_keep_hashes(self):
        self.prepare(calls=16)
        original = self.finish_f2()
        root = self.store.versions / original['id']
        before = confirmation.load_policy(root)
        args = self.store, original['id'], original['revision'], 'repeat-f2'
        child = versions.repeat_study(*args, confirmation_limit=7)
        self.assertEqual(child, versions.repeat_study(*args, confirmation_limit=7))
        with self.assertRaises(StudyError):
            versions.repeat_study(*args, confirmation_limit=8)
        new = self.store.versions / child['id']
        self.assertEqual(confirmation.load_policy(new),
                         {**before, 'max_candidates': 7, 'confirmation_experiments': 7})
        self.assertEqual(self.store.detail(original['id']), original)
        self.start_search(child['id'])
        detail = self.finish_f2()
        self.assertEqual(len(detail['search']), 8)
        self.assertEqual(detail['confirmation']['plan']['m'], 7)
        self.assertEqual(len(detail['confirmation']['results']), 7)
        self.assertEqual(detail['confirmation']['plan']['mode'], 'exploratory')

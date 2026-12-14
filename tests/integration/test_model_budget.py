from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time
import unittest
from unittest.mock import patch
from uuid import uuid4

from blindspot.exports import journal
from blindspot.model_budget import bind_decision, get_call, reserve, settle
from blindspot.storage import StudyStore, digest


URI = 'gpt://fixture/yandexgpt-5.1'
VERSION = '2025.01.10'


class ModelBudgetTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = StudyStore(Path(temp.name))
        self.store.initialize()

    def study(self, money=100, calls=3, tokens=64):
        root = self.store.directory / str(uuid4())
        root.mkdir()
        policy = json.loads(Path('examples/binary/policy.json').read_text())
        policy.update(paid=True, money_limit=money, language={
            'model_uri': URI, 'model_version': VERSION, 'input_rub_per_1k': .8,
            'output_rub_per_1k': 1.2, 'max_tokens': tokens, 'max_calls': calls})
        path = root / 'policy.json'
        path.write_text(json.dumps(policy))
        study = self.store.create(root, {path.name: digest(path)}, str(uuid4()))['id']
        with self.store.connection(write=True) as db:
            db.execute("UPDATE research SET stage='поиск' WHERE id=?", (study,))
            now = time()
            db.execute("""INSERT INTO experiment VALUES (?,?,'baseline','сохранён',?,?,?,NULL,100,42)""",
                       (study, str(uuid4()), now - 1, now + 120, now))
        return study

    def request(self, role='researcher'):
        return {'id': str(uuid4()), 'role': role, 'deadline': time() + 60,
                'prompt': {'task': {}}, 'schema': {'type': 'object'},
                'sources': [{'id': 'method:segment', 'origin': 'C2', 'version': '1'}]}

    def success(self, request):
        return {'id': request['id'], 'outcome': 'ok', 'model_uri': URI, 'model_version': VERSION,
                'input_tokens': 12, 'output_tokens': 4, 'response': {'choice': request['role']}}

    def queued_request(self, study):
        task_id = str(uuid4())
        now = time()
        with self.store.connection(write=True) as db:
            db.execute("""INSERT INTO search_job(id,research_id,status,created,deadline,method)
                          VALUES (?,?,'выполняется',?,?,'segment')""", (task_id, study, now, now + 60))
        return {**self.request(), 'task_id': task_id}

    def test_scheduled_identical_requests_have_only_one_reservation_even_with_new_ids(self):
        study = self.study(calls=12, money=600)
        request = self.queued_request(study)
        first = reserve(self.store, study, request)
        settle(self.store, study, {'id': first['id'], 'outcome': 'error', 'before_send': True})

        def attempt(_):
            try:
                return reserve(self.store, study, {**request, 'id': str(uuid4())})
            except ValueError as error:
                self.assertIn('повтор', str(error))

        with ThreadPoolExecutor(max_workers=4) as pool:
            reserved = list(filter(None, pool.map(attempt, range(8))))
        self.assertEqual(len(reserved), 1)
        settle(self.store, study, self.success(reserved[0]))
        self.assertIsNone(attempt(0))
        self.assertEqual(self.store.detail(study)['model_budget']['calls_used'], 2)

    def test_scheduled_researcher_cannot_take_last_call(self):
        study = self.study(calls=2)
        request = self.queued_request(study)
        first = reserve(self.store, study, request)
        settle(self.store, study, self.success(first))
        with self.assertRaisesRegex(ValueError, 'лимит'):
            reserve(self.store, study, {**request, 'id': str(uuid4()), 'prompt': {'task': {'next': 2}}})
        critic = {**request, 'id': str(uuid4()), 'role': 'critic', 'prompt': {'task': {'proposal': {}}}}
        self.assertEqual(reserve(self.store, study, critic)['role'], 'critic')

    def test_visible_spend_changes_only_on_verified_usage(self):
        study = self.study(money=27)
        first = reserve(self.store, study, self.request())
        self.assertEqual(self.store.detail(study)['model_budget']['usage_microrub'], 0)
        settle(self.store, study, self.success(first))
        second = reserve(self.store, study, self.request('critic'))
        self.assertEqual(self.store.detail(study)['model_budget'], {
            'calls_used': 2, 'accounted_microrub': 26_305_600, 'usage_microrub': 14_400,
        })
        with self.assertRaisesRegex(ValueError, 'бюджет'):
            reserve(self.store, study, self.request())
        settle(self.store, study, self.success(second))
        self.assertEqual(self.store.detail(study)['model_budget']['usage_microrub'], 28_800)

    def test_scoped_reply_limit_applies_only_to_future_reservations(self):
        from blindspot.input_schema import LanguagePolicy
        study, other = self.study(tokens=4096), self.study(tokens=4096)
        policy = self.store.versions / study / 'inputs/policy.json'
        original = policy.read_bytes()
        language = LanguagePolicy.model_validate(json.loads(original)['language']).model_dump()
        profile = self.store.directory / 'profile.json'
        profile.write_text(json.dumps(dict(paid=True, money_limit=100, language={**language, 'max_tokens': 8192},
                                           output_limits={study: 8192})))
        old = reserve(self.store, study, self.request())
        with patch.dict('os.environ', BLINDSPOT_PROFILES=str(profile.parent)):
            self.assertEqual(reserve(self.store, other, self.request())['max_output_tokens'], 4096)
            new = reserve(self.store, study, self.request())
            self.assertEqual((new['max_output_tokens'], new['generation']['max_tokens']), (8192, 8192))
            self.assertEqual(new['reserved_microrub'], 36_044_800)
            billed = settle(self.store, study, {**self.success(new), 'output_tokens': 5000})
            self.assertEqual(billed['status'], 'ok')
            oversized = reserve(self.store, study, self.request())
            failed = settle(self.store, study, {**self.success(oversized), 'output_tokens': 8193})
            self.assertEqual(failed['billing'], 'upper_bound')
        self.assertEqual(get_call(self.store, study, old['id']), old)
        self.assertEqual(old['max_output_tokens'], 4096)
        self.assertEqual(policy.read_bytes(), original)

    def test_parallel_reservation_crash_then_exact_settlement(self):
        # 32,768 input tokens and 64 output tokens reserve 26.2912 RUB.
        study = self.study(money=26.3)
        requests = [self.request() for _ in range(8)]

        def attempt(body):
            try:
                return reserve(self.store, study, body)
            except ValueError as exc:
                self.assertIn('лимит', str(exc))
                return None

        with ThreadPoolExecutor(8) as pool:
            funded, = [r for r in pool.map(attempt, requests) if r is not None]
        self.assertEqual(funded['accounted_microrub'], 26_291_200)
        self.store.initialize()
        self.assertEqual(get_call(self.store, study, funded['id']), funded)
        with self.assertRaisesRegex(ValueError, 'уже зарезервировано'):
            reserve(self.store, study, funded)
        exported, = journal(self.store, study)['model_calls']
        self.assertEqual(exported['billing'], 'upper_bound')
        outcome = settle(self.store, study, self.success(funded))
        self.assertEqual(outcome['status'], 'ok')
        self.assertEqual(outcome['accounted_microrub'], 14_400)
        self.assertEqual(settle(self.store, study, {**self.success(funded), 'input_tokens': 1}), outcome)
        self.assertEqual(self.store.detail(study)['model_budget'], {
            'calls_used': 1, 'accounted_microrub': 14_400, 'usage_microrub': 14_400,
        })
        # 26.3 - 0.0144 < the required full reserve.
        with self.assertRaisesRegex(ValueError, 'бюджет'):
            reserve(self.store, study, self.request())

    def test_failed_retries_unknown_identity_and_invalid_usage_never_refund(self):
        study = self.study(money=100, calls=3)
        for patch_body in [{'outcome': 'error', 'reason': 'Тайм-аут.', 'input_tokens': None},
                           {'model_version': 'different'}, {'output_tokens': -1}]:
            attempt = reserve(self.store, study, self.request())
            result = settle(self.store, study, {**self.success(attempt), **patch_body})
            self.assertEqual(result['status'], 'error')
            self.assertEqual(result['billing'], 'upper_bound')
            self.assertEqual(result['accounted_microrub'], result['reserved_microrub'])
        with self.assertRaisesRegex(ValueError, 'лимит'):
            reserve(self.store, study, self.request())
        self.assertEqual(len(journal(self.store, study)['model_calls']), 3)
        self.assertEqual(self.store.detail(study)['model_budget']['usage_microrub'], 0)

    def test_stop_and_late_verified_responses_are_billed_and_discarded(self):
        study = self.study()
        request1 = reserve(self.store, study, self.request())
        with patch('blindspot.model_budget.time', return_value=request1['deadline'] + 1):
            late = settle(self.store, study, self.success(request1))
            self.assertEqual((late['status'], late['billing']), ('error', 'usage'))
            self.assertNotIn('response', late)
        request2 = reserve(self.store, study, self.request())
        with self.store.connection(write=True) as db:
            db.execute("UPDATE research SET stage='остановлена' WHERE id=?", (study,))
        cancelled = settle(self.store, study, self.success(request2))
        self.assertEqual((cancelled['status'], cancelled['billing']), ('error', 'usage'))
        self.assertEqual(self.store.detail(study)['model_budget']['usage_microrub'], 28_800)
        self.assertNotIn('response', cancelled)
        with self.assertRaisesRegex(ValueError, 'остановлен'):
            reserve(self.store, study, self.request())

    def test_known_unsent_call_releases_money_and_still_uses_an_attempt(self):
        study = self.study(money=26.3, calls=2)
        req = reserve(self.store, study, self.request())
        refused = settle(self.store, study, {'id': req['id'], 'outcome': 'error',
                                             'reason': 'Нет токена ВМ.', 'before_send': True})
        self.assertEqual((refused['billing'], refused['accounted_microrub']), ('not_sent', 0))
        self.assertEqual(self.store.detail(study)['model_budget'], {
            'calls_used': 1, 'accounted_microrub': 0, 'usage_microrub': 0,
        })
        next_call = reserve(self.store, study, self.request())
        settle(self.store, study, self.success(next_call))
        with self.assertRaisesRegex(ValueError, 'лимит'):
            reserve(self.store, study, self.request())

    def test_queue_restart_or_deadline_invalidates_reply_and_new_calls(self):
        study = self.study()
        task_id = str(uuid4())
        now = time()
        with self.store.connection(write=True) as db:
            db.execute("""INSERT INTO search_job(id,research_id,status,created,deadline,method)
                          VALUES (?,?,'выполняется',?,?,'segment')""", (task_id, study, now, now + 5))
        request = reserve(self.store, study, {**self.request(), 'task_id': task_id})
        self.assertEqual(request['deadline'], now + 5)
        with self.store.connection(write=True) as db:
            db.execute("UPDATE search_job SET status='ошибка' WHERE id=?", (task_id,))
        self.assertEqual(settle(self.store, study, self.success(request))['status'], 'error')
        with self.assertRaisesRegex(ValueError, 'остановлено'):
            reserve(self.store, study, {**self.request(), 'task_id': task_id})

    def test_bind_only_validated_role_responses_once(self):
        study = self.study()
        researcher = self.request()
        critic = self.request('critic')
        critic['prompt']['task'] = {'proposal': self.success(researcher)['response']}
        for call in [researcher, critic]:
            reserve(self.store, study, call)
            settle(self.store, study, self.success(call))
        decision = {'call_ids': [researcher['id'], critic['id']], 'proposal': {'choice': 'researcher'},
                    'critic_call_id': critic['id'], 'critique': {'choice': 'critic'},
                    'decision_id': str(uuid4()), 'experiment_id': str(uuid4())}
        with self.store.connection(write=True) as db:
            with self.assertRaisesRegex(ValueError, 'расходится'):
                bind_decision(db, study, {**decision, 'proposal': {'choice': 'other'}})
            bind_decision(db, study, decision)
            with self.assertRaisesRegex(ValueError, 'другим решением'):
                bind_decision(db, study, decision)
        self.assertEqual(get_call(self.store, study, critic['id'])['experiment_id'], decision['experiment_id'])

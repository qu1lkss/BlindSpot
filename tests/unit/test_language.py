import importlib.util
import json
from pathlib import Path
import tempfile
import time
import unittest


class LanguageTest(unittest.TestCase):
    def test_runtime_schema_keeps_validation_outside_unsupported_regex(self):
        from blindspot.language import runtime_schema, Proposal, validate_response
        schema = runtime_schema(Proposal.model_json_schema())
        self.assertNotIn('pattern', json.dumps(schema))
        self.assertEqual(schema['properties']['method']['minLength'], 1)
        with self.assertRaises(ValueError):
            validate_response('critic', json.dumps({'decision':'accept','sources':['x'],'reason':' ', 'feedback':'ok'}),
                              {'fragments':[{'id':'x'}]})

    def test_adapter_available(self):
        self.assertIsNotNone(importlib.util.find_spec('blindspot.language'))

    def test_responses_and_failed_attempts_share_persistent_budget(self):
        from blindspot.language import Ledger, ask
        from blindspot.input_schema import LanguagePolicy
        with tempfile.TemporaryDirectory() as tmp:
            policy = LanguagePolicy(model_uri='gpt://fixture/yandexgpt-5.1', model_version='fixture-1',
                                        input_rub_per_1k=1.0, output_rub_per_1k=1.0, max_calls=3, retries=1)
            ledger = Ledger(Path(tmp), 'study', policy, time.time()+60)
            context = {'query_id': 'q', 'fragments': [{'id': 'passport:x', 'version': '1'}]}
            answer = {'decision': 'accept', 'sources': ['passport:x'], 'reason': 'Проверить', 'feedback': 'Начать опыт'}
            attempts = iter(['oops', json.dumps(answer)])
            result = ask('critic', context, {}, policy, ledger, lambda *args: next(attempts))
            self.assertEqual(result['decision'], 'accept')
            self.assertEqual(ledger.used(), 2)
            self.assertEqual([e['status'] for e in ledger.events()], ['error', 'ok'])
            reopened = Ledger(Path(tmp), 'study', policy, time.time()+600)
            bad = {**answer, 'sources': ['unknown']}
            with self.assertRaisesRegex(ValueError, 'источник|лимит'):
                ask('critic', context, {}, policy, reopened, lambda *a: json.dumps(bad))
            self.assertEqual(reopened.used(), 3)

    def test_timeout_service_error_and_schema_are_diagnostics(self):
        from blindspot.language import Ledger, ask
        from blindspot.input_schema import LanguagePolicy
        for failure in (TimeoutError('Истёк срок'), OSError('AI Studio недоступен'), '{}'):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as tmp:
                policy = LanguagePolicy(model_uri='gpt://fixture/yandexgpt-5.1', model_version='fixture-1',
                                        input_rub_per_1k=1.0, output_rub_per_1k=1.0, retries=0)
                ledger = Ledger(Path(tmp), 's', policy, time.time()+30)
                def generate(*args):
                    if isinstance(failure, Exception):
                        raise failure
                    return failure
                with self.assertRaises(ValueError):
                    ask('researcher', {'query_id': 'q', 'fragments': []}, {}, policy, ledger, generate)
                self.assertEqual(ledger.used(), 1)
                self.assertEqual(ledger.events()[0]['status'], 'error')

    def test_expired_budget_never_calls_model(self):
        from blindspot.language import Ledger, ask
        from blindspot.input_schema import LanguagePolicy
        with tempfile.TemporaryDirectory() as tmp:
            policy = LanguagePolicy(model_uri='gpt://fixture/yandexgpt-5.1', model_version='fixture-1',
                                        input_rub_per_1k=1.0, output_rub_per_1k=1.0)
            ledger = Ledger(Path(tmp), 's', policy, time.time()-1)
            with self.assertRaises(ValueError):
                ask('researcher', {'fragments': []}, {}, policy, ledger,
                    lambda *a: self.fail('Просроченный вызов'))
            self.assertEqual(ledger.used(), 0)

    def test_interrupted_call_stays_charged_and_foreign_ledger_is_rejected(self):
        from blindspot.language import Ledger
        from blindspot.input_schema import LanguagePolicy
        with tempfile.TemporaryDirectory() as tmp:
            policy = LanguagePolicy(model_uri='gpt://fixture/yandexgpt-5.1', model_version='fixture-1',
                                        input_rub_per_1k=1.0, output_rub_per_1k=1.0)
            ledger = Ledger(Path(tmp), 's', policy, time.time()+30)
            ledger.reserve({'role':'researcher'})
            reopened = Ledger(Path(tmp), 's', policy, time.time()+300)
            self.assertEqual(reopened.used(), 1)
            self.assertEqual(reopened.events()[0]['status'], 'interrupted')
            self.assertLessEqual(reopened.deadline, ledger.deadline)
            with self.assertRaises(ValueError):
                Ledger(Path(tmp), 'other', policy, time.time()+300)

    def test_refinement_keeps_parent_and_only_changes_allowed_value(self):
        from blindspot.language import Ledger, ask
        from blindspot.input_schema import LanguagePolicy
        with tempfile.TemporaryDirectory() as directory:
            policy = LanguagePolicy(model_uri='gpt://fixture/yandexgpt-5.1', model_version='fixture-1',
                                        input_rub_per_1k=1.0, output_rub_per_1k=1.0, retries=0)
            ledger = Ledger(directory, 'study', policy, time.time() + 30)
            context = {'method': 'segment', 'feature': 'x', 'fragments': [
                {'id': 'method:segment', 'text': '{"kind":"segment"}'},
                {'id': 'passport:x', 'text': '{}'},
                {'id': 'experiment:one', 'text': '{"rows":100,"selected":25,"reference":75,"effect":0.1}'},
            ]}
            payload = {'required_source': 'experiment:one', 'parent': 'decision-one',
                       'critic_message': 'critic-one', 'candidates': [2, 3],
                       'previous_rule': {'op': 'ge', 'feature': 'x', 'value': 1}}
            result = ask('researcher', context, payload, policy, ledger,
                         lambda *_: '{"value":2,"reason":"Проверим более узкую группу."}')
            self.assertEqual(result['rule']['value'], 2)
            self.assertIn('experiment:one', result['sources'])
            self.assertEqual((result['parent'], result['critic_message']), ('decision-one', 'critic-one'))
            with self.assertRaisesRegex(ValueError, 'кандидатов'):
                ask('researcher', context, payload, policy, ledger,
                    lambda *_: '{"value":1,"reason":"Повтор."}')

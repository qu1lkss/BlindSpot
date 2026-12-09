"""Транспорт доверенного диспетчера. Все ответы HTTP имитируются."""
import io
import json
from pathlib import Path
import ssl
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from urllib.request import HTTPSHandler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
import model_api


class TransportTest(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.config = Path(self.folder.name) / 'config.json'
        self.policy = {
            'transport': 'yandex_ai_studio', 'model_uri': 'gpt://fixture/yandexgpt-5.1',
            'model_version': 'fixture-1', 'max_calls': 6, 'max_tokens': 512,
            'context_tokens': 32768, 'temperature': 0.0, 'retries': 1, 'call_seconds': 10,
            'input_rub_per_1k': 1.0, 'output_rub_per_1k': 1.5, 'prompt_version': '3',
        }
        self.config.write_text(json.dumps({'language': self.policy, 'paid': True, 'money_limit': 50.0}))
        self.api = model_api.YandexAPI(self.policy, money_limit=50.0, config_path=self.config)
        self.event = {'role': 'researcher', 'schema': {'type': 'object'},
                      'prompt': {'system': 'Return JSON', 'context': {'fragments': []}, 'task': {}},
                      'deadline': time.time() + 30}
        self.metadata = {'access_token': 'fixture-token', 'token_type': 'Bearer', 'expires_in': 60}
        self.result = {'modelVersion': 'fixture-1', 'usage': {'inputTextTokens': '5',
                       'completionTokens': '2', 'totalTokens': '7'}, 'alternatives': [
                       {'status': 'ALTERNATIVE_STATUS_FINAL', 'message': {'role': 'assistant', 'text': '{}'}}]}

    def test_completion_body_and_result_for_both_roles(self):
        for role in ('researcher', 'critic', 'result_critic'):
            with self.subTest(role=role), patch.object(model_api, '_request_json',
                    side_effect=[self.metadata, {'result': self.result}]) as send:
                result = self.api.generate({**self.event, 'role': role}, self.event['deadline'])
                self.assertEqual(result, {'content': '{}', 'model_version': 'fixture-1', 'input_tokens': 5,
                                          'output_tokens': 2, 'model_uri': self.policy['model_uri']})
                metadata, paid = send.call_args_list
                self.assertEqual(metadata.args, (model_api.TOKEN_URL,))
                self.assertEqual(metadata.kwargs['headers'], {'Metadata-Flavor': 'Google'})
                self.assertEqual(paid.args, (model_api.COMPLETION_URL,))
                self.assertEqual(paid.kwargs['headers']['Authorization'], 'Bearer fixture-token')
                self.assertEqual(paid.kwargs['headers']['x-data-logging-enabled'], 'false')
                body = json.loads(paid.kwargs['data'])
                self.assertEqual(body['modelUri'], self.policy['model_uri'])
                self.assertEqual(body['jsonSchema'], {'schema': self.event['schema']})
                self.assertEqual(body['completionOptions']['maxTokens'], '512')
                self.assertEqual([m['role'] for m in body['messages']], ['system', 'user'])
                self.assertNotIn('fixture-token', repr(body))
                self.assertNotIn('seed', body)

    def test_identity_and_usage_rejected(self):
        bad_responses = [
            {'modelVersion': 'other'}, {'modelVersion': None}, {'modelUri': 'gpt://other/yandexgpt-5.1'},
            {'alternatives': []}, {'alternatives': [{'status': 'ALTERNATIVE_STATUS_TRUNCATED_FINAL'}]},
            {'usage': {}}, {'usage': {'inputTextTokens': True, 'completionTokens': '2', 'totalTokens': '3'}},
            {'usage': {'inputTextTokens': '5', 'completionTokens': '900', 'totalTokens': '905'}},
            {'usage': {'inputTextTokens': '5', 'completionTokens': '2', 'totalTokens': '1'}},
        ]
        for change in bad_responses:
            with self.subTest(change=change), self.assertRaises(ValueError):
                model_api.completion_result({**self.result, **change}, self.policy)

    def test_truncated_completion_has_billable_usage_only_for_verified_identity(self):
        reply = {**self.result, 'alternatives': [{'status': 'ALTERNATIVE_STATUS_TRUNCATED_FINAL'}]}
        with self.assertRaises(model_api.ProviderResponseError) as paid:
            model_api.completion_result(reply, self.policy)
        self.assertEqual(paid.exception.usage, {'model_uri': self.policy['model_uri'],
                         'model_version': 'fixture-1', 'input_tokens': 5, 'output_tokens': 2})
        for wrong_version in ('01.02.2027', 'untrusted-secret'):
            with self.assertRaises(ValueError) as mismatch:
                model_api.completion_result({**reply, 'modelVersion': wrong_version}, self.policy)
            self.assertFalse(hasattr(mismatch.exception, 'usage'))
            self.assertEqual(wrong_version in str(mismatch.exception), wrong_version == '01.02.2027')

    def test_operator_constraints_and_request_identity_before_network(self):
        for change in ({'model_uri': 'gpt://other/yandexgpt-5.1'}, {'model_version': 'other'},
                       {'input_rub_per_1k': 0.001}, {'context_tokens': 1024}, {'max_calls': 7},
                       {'model_version': 'unknown'}, {'model_uri': 'http://untrusted.invalid'}):
            with self.subTest(change=change), patch.object(model_api, '_request_json') as send:
                with self.assertRaises(ValueError):
                    model_api.YandexAPI({**self.policy, **change}, money_limit=50.0, config_path=self.config).generate(
                        self.event, self.event['deadline'])
                send.assert_not_called()
        with patch.object(model_api, '_request_json') as send, self.assertRaises(ValueError):
            self.api.generate({**self.event, 'model_uri': 'other'}, self.event['deadline'])
        send.assert_not_called()

    def test_uploaded_budget_cannot_raise_operator_ceiling(self):
        api = model_api.YandexAPI(self.policy, money_limit=51.0, config_path=self.config)
        with patch.object(model_api, '_request_json') as send, self.assertRaises(model_api.ProviderPreflightError):
            api.generate(self.event, self.event['deadline'])
        send.assert_not_called()

    def test_metadata_deadline_and_failure_prevent_paid_request(self):
        def delayed_metadata(*args, **kwargs):
            time.sleep(1)
            return self.metadata
        for side_effect in (delayed_metadata, [{}], [ValueError('HTTP 403')]):
            with self.subTest(side_effect=side_effect):
                with patch.object(model_api, '_request_json', side_effect=side_effect) as send:
                    with self.assertRaises(model_api.ProviderPreflightError):
                        self.api.generate(self.event, time.time() + 0.04)
                    self.assertEqual(send.call_count, 1)

    def test_tls_redirects_and_errors_do_not_disclose_credentials(self):
        handler = next(h for h in model_api.OPENER.handlers if isinstance(h, HTTPSHandler))
        self.assertTrue(handler._context.check_hostname)
        self.assertEqual(handler._context.verify_mode, ssl.CERT_REQUIRED)
        redirect = next(h for h in model_api.OPENER.handlers if isinstance(h, model_api.NoRedirect))
        self.assertIsNone(redirect.redirect_request(None, None, 307, 'elsewhere', {}, 'https://elsewhere.invalid'))
        error = HTTPError(model_api.COMPLETION_URL, 403, 'fixture-secret', {}, io.BytesIO(b'fixture-secret'))
        with patch.object(model_api.OPENER, 'open', side_effect=error), self.assertRaises(ValueError) as caught:
            model_api._request_json(model_api.COMPLETION_URL, headers={}, deadline=time.time()+1)
        self.assertEqual(str(caught.exception), 'Сервис модели: HTTP 403.')

    def test_generated_regulation_and_legacy_reading(self):
        from blindspot.input_schema import Policy, LegacyLanguagePolicy, check_policy
        template = ROOT / 'examples/binary/policy.json'
        c1 = self.config.with_name('policy.json')
        subprocess.run([sys.executable, str(ROOT / 'scripts/configure_model.py'), '--output', str(self.config),
                        '--policy-template', str(template), '--policy-output', str(c1),
                        '--model-uri', self.policy['model_uri'], '--model-version', 'fixture-1',
                        '--money-limit', '50', '--input-rub-per-1k', '1.0', '--output-rub-per-1k', '1.5'],
                       check=True)
        new = Policy.model_validate_json(c1.read_text())
        check_policy(new)
        self.assertEqual(new.language.model_dump(), json.loads(self.config.read_text())['language'])
        value = json.loads(template.read_text())
        value['language'] = {'model': 'old', 'model_key': 'old', 'runtime': 'legacy', 'sha256': '0'*64}
        legacy = Policy.model_validate(value)
        self.assertIsInstance(legacy.language, LegacyLanguagePolicy)
        with self.assertRaises(ValueError):
            check_policy(legacy)

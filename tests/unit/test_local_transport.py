"""Транспорт доверенного диспетчера. Все ответы HTTP имитируются."""
import io
import json
import os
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
        environment = patch.dict(os.environ)
        environment.start()
        self.addCleanup(environment.stop)
        os.environ.pop('BLINDSPOT_API_KEY_FILE', None)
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

    def test_api_key_skips_metadata_and_rotates_without_restart(self):
        path = Path(self.folder.name) / 'ai.key'
        os.environ['BLINDSPOT_API_KEY_FILE'] = str(path)
        for secret in ('fixture-key-1', 'fixture-key-2'):
            path.write_text(secret + '\n')
            path.chmod(0o600)
            with patch.object(model_api, '_request_json', return_value={'result': self.result}) as send:
                reply = self.api.generate(self.event, self.event['deadline'])
            send.assert_called_once()
            self.assertEqual(send.call_args.args, (model_api.COMPLETION_URL,))
            self.assertEqual(send.call_args.kwargs['headers']['Authorization'], 'Api-Key ' + secret)
            self.assertNotIn(secret.encode(), send.call_args.kwargs['data'])
            self.assertNotIn(secret, repr(reply))

    def test_broken_key_never_falls_back_or_leaks(self):
        path = Path(self.folder.name) / 'ai.key'
        os.environ['BLINDSPOT_API_KEY_FILE'] = str(path)
        for data, mode in [(None, None), (b'', 0o600), (b'fixture-key', 0o644),
                           (b'fixture-key\r\nInjected: value', 0o600), (b'fixture-key\xff', 0o600),
                           (b'fixture-key' * 2000, 0o600)]:
            if data is not None:
                path.write_bytes(data)
                path.chmod(mode)
            with patch.object(model_api, '_request_json') as send, self.assertRaises(model_api.ProviderPreflightError) as error:
                self.api.generate(self.event, self.event['deadline'])
            send.assert_not_called()
            self.assertNotIn('fixture-key', str(error.exception))
            self.assertNotIn(str(path), str(error.exception))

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

    def test_chat_default_output_registers_models_separately(self):
        for name in ('test-chat-1', 'test-chat-2'):
            subprocess.run([sys.executable, str(ROOT / 'scripts/configure_model.py'),
                            '--api', 'chat', '--model-uri', 'gpt://fixture/' + name, '--context-tokens', '8192',
                            '--money-limit', '100', '--input-rub-per-1k', '1', '--output-rub-per-1k', '2'],
                           cwd=self.folder.name, check=True)
        directory = Path(self.folder.name) / 'models/yandex.d'
        self.assertEqual({json.loads(path.read_bytes())['language']['model_uri'] for path in directory.glob('*.json')},
                         {'gpt://fixture/test-chat-1', 'gpt://fixture/test-chat-2'})

    def test_chat_length_is_distinct_from_refusal_and_filter(self):
        verified = {'model': self.policy['model_uri'],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 512, 'total_tokens': 522}}
        for reason, refusal, expected in [('length', None, 'output_limit'), ('stop', None, 'output_limit'),
                                          ('length', 'refused', None),
                                          ('content_filter', None, None), ('stop', 'refused', None)]:
            choice = {'finish_reason': reason, 'message': {'role': 'assistant', 'content': '', 'refusal': refusal}}
            with self.subTest(reason=reason, refusal=refusal), self.assertRaises(model_api.ProviderResponseError) as exc:
                model_api.chat_result({**verified, 'choices': [choice]}, self.policy)
            self.assertEqual(getattr(exc.exception, 'error_code', None), expected)
            self.assertEqual(exc.exception.usage['output_tokens'], 512)

    def test_chat_optional_response_formats(self):
        for mode in ('prompt', 'json_object'):
            request = model_api.chat_request({**self.policy, 'response_format': mode}, 'system', 'task',
                                             self.event['schema'])
            self.assertIn(json.dumps(self.event['schema']), request['messages'][0]['content'])
            if mode == 'prompt':
                self.assertNotIn('response_format', request)
                self.assertIn('no Markdown', request['messages'][0]['content'])
            else:
                self.assertEqual(request['response_format'], {'type': 'json_object'})

    def test_prompt_accepts_only_one_complete_json_block(self):
        from blindspot.language import parse_reply, build_request
        policy = {**self.policy, 'api': 'chat', 'response_format': 'prompt'}
        context = {'fragments': [{'id': 'method:segment'}]}
        _, schema = build_request('critic', context, {})
        value = dict(decision='accept', sources=['method:segment'], reason='Проверка', feedback='Проверить')
        raw = json.dumps(value, ensure_ascii=False)
        fence = chr(96) * 3

        def parse(content):
            body = {'model': policy['model_uri'],
                    'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 14},
                    'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': content}}]}
            answer = model_api.chat_result(body, policy)
            return parse_reply('critic', answer['content'], context, {}, schema)

        for message in [raw, f'\ufeff{raw}', f'{fence}json\n{raw}\n{fence}', f'  {fence}JSON\r\n{raw}\r\n{fence}  ',
                        f'{fence}\n{raw}\n{fence}']:
            with self.subTest(message=message):
                self.assertEqual(parse(message), value)
        for message in [raw + raw, f'Comment\n{raw}', f'{fence}json\n{raw}\n{fence} trailing',
                        f'{fence}json\n{raw}\n{fence}\n{fence}json\n{raw}\n{fence}',
                        f'{fence}json\n{raw[:-1]}\n{fence}', f'{fence}python\n{raw}\n{fence}',
                        raw.replace('method:segment', 'method:unknown'), '{"decision":"reject",' + raw[1:]]:
            with self.subTest(message=message), self.assertRaises(ValueError):
                parse(message)

    def test_reserved_output_limit_is_checked_and_used_per_request(self):
        policy = {**self.policy, 'api': 'chat', 'model_version': 'qwen', 'model_uri': 'gpt://fixture/qwen',
                  'max_tokens': 4096}
        self.config.write_text(json.dumps(dict(language={**policy, 'max_tokens': 8192}, paid=True, money_limit=50)))
        api = model_api.YandexAPI(policy, money_limit=50, config_path=self.config)
        reply = {'model': policy['model_uri'], 'usage': {'prompt_tokens': 10, 'completion_tokens': 5000,
                                                         'total_tokens': 5010},
                 'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': '{}'}}]}
        for role in ('researcher', 'critic', 'result_critic'):
            with patch.object(model_api, '_request_json', side_effect=[self.metadata, reply]) as send:
                result = api.generate({**self.event, 'role': role, 'max_output_tokens': 8192}, self.event['deadline'])
                self.assertEqual(json.loads(send.call_args.kwargs['data'])['max_tokens'], 8192)
                self.assertEqual(result['output_tokens'], 5000)
        self.assertEqual(api.policy['max_tokens'], 4096)
        with patch.object(model_api, '_request_json') as send, self.assertRaises(model_api.ProviderPreflightError):
            api.generate({**self.event, 'max_output_tokens': 8193}, self.event['deadline'])
        send.assert_not_called()

    def test_chat_profiles_and_new_models(self):
        from blindspot.input_schema import LanguagePolicy
        profiles = self.config.with_suffix('.d')
        profiles.mkdir()
        for name in ('qwen3.6-35b-a3b', 'future-model-42'):
            path = profiles / (name + '.json')
            uri = 'gpt://fixture/' + name
            subprocess.run([sys.executable, str(ROOT / 'scripts/configure_model.py'), '--output', str(path),
                            '--api', 'chat', '--model-uri', uri, '--context-tokens', '262144',
                            '--max-tokens', '4096', '--money-limit', '500',
                            '--input-rub-per-1k', '1', '--output-rub-per-1k', '1.5'], check=True)
            policy = json.loads(path.read_bytes())['language']
            self.assertEqual(LanguagePolicy.model_validate(policy).model_dump(), policy)
            api = model_api.YandexAPI(policy, money_limit=350, config_path=self.config)
            reply = {'model': uri, 'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 14},
                     'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': '{}'}}]}
            for role in ('researcher', 'critic', 'result_critic'):
                with patch.object(model_api, '_request_json', side_effect=[self.metadata, reply]) as send:
                    result = api.generate({**self.event, 'role': role}, self.event['deadline'])
                self.assertEqual(result, dict(content='{}', model_uri=uri, model_version=name,
                                              input_tokens=10, output_tokens=4))
                call = send.call_args_list[-1]
                self.assertEqual(call.args, ('https://ai.api.cloud.yandex.net/v1/chat/completions',))
                self.assertEqual(call.kwargs['headers']['OpenAI-Project'], 'fixture')
                self.assertEqual(call.kwargs['headers']['Authorization'], 'Bearer fixture-token')
                body = json.loads(call.kwargs['data'])
                self.assertEqual(body['model'], uri)
                self.assertEqual(body['response_format']['json_schema']['schema'], self.event['schema'])
                self.assertEqual(body['max_tokens'], 4096)
                self.assertEqual(json.loads(body['messages'][1]['content'])['task'], {})
            for canonical in (uri + '/latest', name + '/latest', 'gpt://' + name, 'gpt://' + name + '/latest'):
                result = model_api.chat_result({**reply, 'model': canonical}, policy)
                self.assertEqual(result['model_uri'], uri)
                self.assertEqual(result['input_tokens'], 10)
            for change in ({'model': 'gpt://other/' + name}, {'model': 'gpt://other/' + name + '/latest'},
                           {'model': uri + '/rc'}, {'model': 'gpt://' + name + '/rc'},
                           {'model': 'another-model'}, {'model': None},
                           {'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 11}}):
                with patch.object(model_api, '_request_json', side_effect=[self.metadata, {**reply, **change}]):
                    with self.assertRaises(ValueError) as error:
                        api.generate(self.event, self.event['deadline'])
                    self.assertFalse(hasattr(error.exception, 'usage'))
            for change in ({'finish_reason': 'length'}, {'message': {'role': 'assistant', 'refusal': 'no', 'content': '{}'}}):
                rejected = {**reply, 'choices': [{**reply['choices'][0], **change}]}
                with patch.object(model_api, '_request_json', side_effect=[self.metadata, rejected]):
                    with self.assertRaises(model_api.ProviderResponseError) as error:
                        api.generate(self.event, self.event['deadline'])
                    self.assertEqual(error.exception.usage['output_tokens'], 4)
            for change in ({'context_tokens': 32768}, {'api': 'text_generation'}, {'response_format': 'prompt'},
                           {'input_rub_per_1k': 0.5}, {'model_uri': 'gpt://fixture/other-2'}):
                with patch.object(model_api, '_request_json') as send, self.assertRaises(model_api.ProviderPreflightError):
                    model_api.YandexAPI({**policy, **change}, money_limit=100, config_path=self.config).generate(
                        self.event, self.event['deadline'])
                send.assert_not_called()

    def test_cloud_uri_and_explicit_version(self):
        from blindspot.input_schema import LanguagePolicy
        for invalid in ('../bad', 'name?redirect=1', 'model/../other', 'abc#key', 'm%2fkey', 'a b', 'model//tag'):
            with self.assertRaises(ValueError):
                LanguagePolicy.model_validate({**self.policy, 'model_uri': 'gpt://folder/' + invalid})
        with self.assertRaises(ValueError):
            LanguagePolicy.model_validate({**self.policy, 'api': 'chat', 'model_version': 'wrong'})
        self.assertEqual(LanguagePolicy.model_validate(self.policy).model_dump(), self.policy)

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

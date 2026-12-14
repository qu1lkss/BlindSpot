"""Сквозной прогон на отдельном локальном Compose-проекте с имитатором REST."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from uuid import uuid4
from unittest.mock import patch

from study_client import Client
from check_context import saved_baseline

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
import model_api
from search_worker import launch, docker


def run(url, project, chat=False):
    client = Client(url)
    folder = ROOT / 'examples/binary'
    uri = 'gpt://test-folder/qwen3.6-35b-a3b' if chat else 'gpt://test-folder/yandexgpt-5.1'
    language = dict(transport='yandex_ai_studio', prompt_version='3', model_uri=uri,
                    model_version='test-release', max_calls=12, call_seconds=45, max_tokens=768,
                    context_tokens=32768, retries=0, temperature=0.0, input_rub_per_1k=1., output_rub_per_1k=1.)
    if chat:
        language.update(api='chat', model_version='qwen3.6-35b-a3b', context_tokens=262144)
    settings = {'language': language, 'paid': True, 'money_limit': 1250. if chat else 250.}
    policy = {**json.loads((folder / 'policy.json').read_bytes()), **settings}
    marker = 'private-row-' + uuid4().hex
    query = 'Локальная строка FTS, которую диспетчер не должен передавать'
    data = io.StringIO()
    writer = csv.writer(data)
    with (folder / 'data.csv').open() as stream:
        reader = csv.reader(stream)
        writer.writerow(next(reader))
        for key, *values in reader:
            writer.writerow([marker + key, *values])
    status, study = client.upload(folder, {'policy': json.dumps(policy).encode(), 'data': data.getvalue().encode()})
    assert status == 201, study
    for op in ('validate', 'prepare'):
        status, study = client.command(study, op)
        assert status == 200 and study.get('valid', True), study
    study_id = study['id']
    saved_baseline(client, study, project)
    check = launch(study_id, project)
    assert check['network_interfaces'] == ['lo'] and check['input_readonly']
    assert not any(check[k] for k in ('f2_visible', 'database_visible', 'shared_home_visible', 'socket_visible'))
    calls = []
    mock_credential = uuid4().hex
    failure = None

    def service(endpoint, *, headers, data=None, deadline):
        if endpoint == model_api.TOKEN_URL:
            assert headers == {'Metadata-Flavor': 'Google'}
            return {'token_type': 'Bearer', 'expires_in': 600, 'access_token': mock_credential}
        assert endpoint == (model_api.CHAT_URL if chat else model_api.COMPLETION_URL)
        assert headers['Authorization'] == 'Bearer ' + mock_credential
        body = json.loads(data)
        assert body['model' if chat else 'modelUri'] == uri and marker not in data.decode() and query not in data.decode()
        message = json.loads(body['messages'][1]['content' if chat else 'text'])
        context, payload = message['context'], message['task']
        assert set(context) == {'feature', 'method', 'fragments'}
        for fragment in context['fragments']:
            assert set(fragment) == {'id', 'version', 'kind', 'text'}
            if fragment['kind'] in ('baseline', 'experiment'):
                assert set(json.loads(fragment['text'])) <= {'rows','selected','reference','accuracy','macro_f1','effect'}
        output = body['response_format']['json_schema'] if chat else body['jsonSchema']
        schema = output['schema']['properties']
        sources = [f['id'] for f in context['fragments']]
        if 'proposal' in payload:
            role = 'critic'
            answer = dict(decision='accept', reason='Допустимо', feedback='Проверить на F1', sources=sources)
        elif 'selected_accuracy' in payload:
            role = 'result_critic'
            answer = dict(decision='refine', feedback='Проверить другой порог по измерениям F1')
        elif 'value' in schema:
            role = 'researcher'
            answer = dict(value=payload['candidates'][0], reason='Уточнение порога по опыту')
        else:
            role = 'researcher'
            answer = dict(method=context['method'], feature=context['feature'], kind='segment',
                          rule=dict(op='le', feature=context['feature'], value=payload['candidates'][1]),
                          parameters={}, sources=sources, reason='Проверка порога', label_condition='',
                          parent=None, critic_message=None)
        calls.append(role)
        if failure == 'denied':
            raise ValueError('AI Studio: HTTP 403.')
        if failure == 'timeout':
            raise TimeoutError('AI Studio: истёк срок обращения.')
        if failure == 'unknown_source':
            answer['sources'] = ['experiment:missing']
        if failure == 'bad_schema':
            answer = {}
        if chat:
            return {'model': 'gpt://other/qwen3.6-35b-a3b' if failure == 'identity' else uri,
                    'choices': [{'finish_reason': 'stop', 'message': {'role': 'assistant', 'content': json.dumps(answer)}}],
                    'usage': {'prompt_tokens': 103, 'completion_tokens': 55, 'total_tokens': 158}}
        return {'result': {'modelVersion': 'other-version' if failure == 'identity' else 'test-release',
                           'alternatives': [{'status':'ALTERNATIVE_STATUS_FINAL',
                                             'message': {'role':'assistant','text':json.dumps(answer)}}],
                           'usage': {'inputTextTokens':'103','completionTokens':'55','totalTokens':'158'}}}

    with tempfile.TemporaryDirectory() as tmp:
        config = Path(tmp) / 'settings.json'
        # Обычная очередь API и штатный диспетчер. Отсутствующий файл владельца
        # останавливает обращение ещё до получения IAM-токена.
        _, ready = client.request('/studies/' + study_id)
        status, queued = client.command(ready, 'search')
        assert status == 202, queued
        environment = {**os.environ, 'PYTHONPATH': str(ROOT / 'src'), 'BLINDSPOT_MODEL_CONFIG': str(config)}
        subprocess.run([sys.executable, 'scripts/dispatch_jobs.py', '--once', '--project', project],
                       check=True, env=environment, timeout=120)
        _, refused = client.request('/studies/' + study_id)
        assert refused['search_job']['status'] == 'ошибка' and not refused['search']
        config.write_text(json.dumps(settings))
        task = {'method': 'segment', 'feature': 'x0', 'query': query}
        with patch.dict(os.environ, BLINDSPOT_MODEL_CONFIG=str(config)), patch.object(model_api, '_request_json', service):
            service_errors = ['denied', 'timeout', 'identity']
            invalid_replies = ['unknown_source', 'bad_schema']
            failures = service_errors + invalid_replies
            for failure in failures:
                rejected = launch(study_id, project, action='agents', extra=task)
                if failure in invalid_replies:
                    # Диспетчер сообщает о пропуске шага. Причина остаётся в журнале.
                    assert rejected == {'status': 'invalid_reply'}, failure
                else:
                    assert rejected['status'] == 'error' and rejected['reason'], failure
                _, snapshot = client.request('/studies/' + study_id)
                assert snapshot['search'] == []
            failure = None
            first = launch(study_id, project, action='agents', extra=task)
            assert first['status'] == 'completed', first.get('reason')
            second = launch(study_id, project, action='agents', extra={**task, 'parent': first['decision_id']})
            assert second['status'] == 'completed', second.get('reason')
        assert calls == ['researcher'] * len(failures) + ['researcher','critic','result_critic','researcher','critic'], calls
        for action in ('freeze', 'confirm'):
            _, detail = client.request('/studies/' + study_id)
            status, result = client.command(detail, action)
            assert status == 200, result
        prefix = f'{url}/studies/{study_id}/exports/'
        with urlopen(prefix + 'o2', timeout=30) as response:
            assert 'attachment;' in response.headers['Content-Disposition']
            raw = response.read()
            assert hashlib.sha256(raw).hexdigest() == response.headers['X-Content-SHA256']
            assert marker not in raw.decode() and mock_credential not in raw.decode()
            journal = json.loads(raw)
        config_error, *evidence = journal['model_calls']
        assert config_error['billing'] == 'not_sent' and config_error['accounted_microrub'] == 0
        assert config_error['task_id'] == queued['operation_id']
        assert [r['role'] for r in evidence] == calls
        assert all(r['status'] == 'error' and r['reason'] for r in evidence[:len(failures)])
        assert all(r['billing'] == 'upper_bound' and not r.get('error_code')
                   for r in evidence[:len(service_errors)])
        assert all(r['billing'] == 'usage' and r['error_code'] == 'invalid_reply'
                   for r in evidence[len(service_errors):len(failures)])
        assert all(r['status'] == 'ok' and r['model_version'] == language['model_version'] and
                   r['model_uri'] == uri and r['api'] == language.get('api', 'text_generation') and
                   r['input_tokens'] == 103 and r['output_tokens'] == 55 and r['experiment_id'] and
                   r['accounted_microrub'] == 158000 and r['sources'] for r in evidence[len(failures):])
        assert journal['model_budget']['calls_used'] == len(calls) + 1
        with urlopen(prefix + 'o3', timeout=30) as response:
            package = response.read()
            assert hashlib.sha256(package).hexdigest() == response.headers['X-Content-SHA256']
            assert mock_credential.encode() not in package
        controller = docker('compose', '-p', project, 'ps', '-q', 'controller')
        image = docker('inspect', '--format', '{{.Image}}', controller)
        # Передаём пакет непосредственно в автономный контейнер без сети и сервисного аккаунта.
        script = """
import sys, json
from pathlib import Path
from blindspot.exports import replay
archive = Path('/tmp/o3.zip')
archive.write_bytes(sys.stdin.buffer.read())
print(json.dumps(replay(archive, Path('/tmp'), sys.argv[1])))
"""
        repeated = json.loads(subprocess.check_output(
            ['docker','run','--network','none','--rm','-i','--pull','never',image,
             'python','-c',script,second['experiment_id']], input=package, timeout=120))
        assert repeated['model_calls'] == 0 and repeated['effect_difference'] == 0
        assert second['result']['sha256'] == repeated['result']['sha256']
        print(json.dumps({'transport':'REST simulator', 'failures':failures, 'roles':calls[len(failures):], 'published_F1':2,
                          'replay_model_calls':0, 'effect_difference':0, 'isolation':check['network_interfaces']}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', required=True)
    parser.add_argument('--project', required=True)
    args = parser.parse_args()
    run(args.url, args.project)
    run(args.url, args.project, chat=True)

"""Синхронный REST-адаптер доверенного диспетчера на Linux-ВМ."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import signal
import ssl
import stat
import sys
import time
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blindspot.cloud_contract import check_language, operator_profiles

TOKEN_URL = 'http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token'
COMPLETION_URL = 'https://ai.api.cloud.yandex.net/foundationModels/v1/completion'
CHAT_URL = 'https://ai.api.cloud.yandex.net/v1/chat/completions'
MAX_RESPONSE = 1024 * 1024


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


# Обе службы вызываются напрямую. Перенаправление не должно переносить токен или контекст.
OPENER = build_opener(ProxyHandler({}), NoRedirect(), HTTPSHandler(context=ssl.create_default_context()))


def remaining(deadline):
    seconds = deadline - time.time()
    if not math.isfinite(seconds) or seconds <= 0:
        raise TimeoutError('Истёк срок обращения к сервису модели.')
    return seconds


@contextmanager
def request_deadline(deadline):
    # Тайм-аут сокета ограничивает одну операцию. Будильник главного потока
    # диспетчера также охватывает DNS, получение IAM-токена и весь ответ.
    def expired(signum, frame):
        raise TimeoutError('Истёк срок обращения к сервису модели.')

    seconds = remaining(deadline)
    old_handler = signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
        remaining(deadline)
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old_handler)


def _request_json(url, *, headers, data=None, deadline):
    service = 'Метаданные ВМ' if url == TOKEN_URL else 'Сервис модели'
    request = Request(url, headers=headers, data=data)
    try:
        with OPENER.open(request, timeout=remaining(deadline)) as response:
            if response.status != 200:
                raise ValueError(f'{service}: HTTP {response.status}.')
            raw = response.read(MAX_RESPONSE + 1)
    except HTTPError as error:
        error.close()  # Тело, заголовки и reason могут содержать чувствительные данные.
        raise ValueError(f'{service}: HTTP {error.code}.') from None
    except TimeoutError:
        raise TimeoutError(f'{service}: истёк срок обращения.') from None
    except (OSError, URLError, HTTPException):
        raise ValueError(f'{service}: соединение недоступно.') from None
    remaining(deadline)
    if len(raw) > MAX_RESPONSE:
        raise ValueError(f'{service}: ответ превышает предел 1 МБ.')
    try:
        body = json.loads(raw)
    except (ValueError, RecursionError):
        raise ValueError(f'{service}: некорректный JSON.') from None
    if not isinstance(body, dict):
        raise ValueError(f'{service}: ожидался JSON-объект.')
    return body


def count_tokens(value):
    # protobuf JSON представляет int64 строкой. Часть REST-клиентов возвращает int.
    if type(value) is int and 0 <= value <= 2**63 - 1:
        return value
    if isinstance(value, str) and re.fullmatch(r'0|[1-9][0-9]{0,17}', value):
        return int(value)
    raise ValueError('Сервис модели: некорректный счётчик токенов.')


class ProviderResponseError(ValueError):
    """Непригодный ответ после подтверждённого платного вызова."""
    def __init__(self, message, usage):
        super().__init__(message)
        self.usage = usage


class OutputLimitError(ProviderResponseError):
    error_code = 'output_limit'

    def __init__(self, verified):
        super().__init__('Модель исчерпала лимит длины ответа.', verified)


def completion_result(body, policy):
    # В примерах REST используется result, справочник метода также
    # описывает непосредственно объект CompletionResponse.
    result = body.get('result', body)
    version = result.get('modelVersion') if isinstance(result, dict) else None
    if version != policy['model_version']:
        # В журнал разрешены только короткие числовые номера/даты выпуска.
        detail = (f' Получена версия {version}.'
                  if isinstance(version, str) and re.fullmatch(r'[0-9]{1,4}([.-][0-9]{1,4}){1,3}', version) else '')
        raise ValueError('Сервис модели: версия ответа не совпадает с регламентом.' + detail)
    if result.get('modelUri', policy['model_uri']) != policy['model_uri']:
        raise ValueError('Сервис модели: URI модели не совпадает с регламентом.')
    try:
        usage = result['usage']
        input_tokens = count_tokens(usage['inputTextTokens'])
        output_tokens = count_tokens(usage['completionTokens'])
        total = count_tokens(usage['totalTokens'])
    except (TypeError, KeyError):
        raise ValueError('Сервис модели: отсутствуют сведения о расходе токенов.') from None
    verified = verified_usage(policy, input_tokens, output_tokens, total)
    return {'content': completion_text(result, verified), **verified}


def verified_usage(policy, input_tokens, output_tokens, total):
    if (not 0 < input_tokens <= policy['context_tokens'] or not 0 <= output_tokens <= policy['max_tokens']
            or total != input_tokens + output_tokens or total > policy['context_tokens']):
        raise ValueError('Сервис модели: расход токенов не согласуется с пределами запроса.')
    return {'model_uri': policy['model_uri'], 'model_version': policy['model_version'],
            'input_tokens': input_tokens, 'output_tokens': output_tokens}


def completion_text(result, verified):
    try:
        alternatives = result['alternatives']
        if not isinstance(alternatives, list) or len(alternatives) != 1:
            raise ProviderResponseError('Сервис модели: ожидалась одна альтернатива.', verified)
        item = alternatives[0]
        if item['status'] == 'ALTERNATIVE_STATUS_TRUNCATED_FINAL':
            raise OutputLimitError(verified)
        if item['status'] != 'ALTERNATIVE_STATUS_FINAL':
            raise ProviderResponseError('Сервис модели: ответ не завершён или отклонён.', verified)
        message = item['message']
        if set(message) != {'role', 'text'} or message['role'] != 'assistant':
            raise ProviderResponseError('Сервис модели: ожидалось текстовое сообщение ассистента.', verified)
        content = message['text']
        if not isinstance(content, str) or not content.strip() or verified['output_tokens'] == 0:
            raise ProviderResponseError('Сервис модели: отсутствует итоговый текст или расход на его генерацию.', verified)
    except (TypeError, KeyError):
        raise ProviderResponseError('Сервис модели: некорректная структура ответа.', verified) from None
    return content


def chat_result(body, policy):
    # Chat Completions возвращает версионный URI в model, без отдельного modelVersion.
    uri = policy['model_uri']
    model_id = uri.split('/', 3)[-1]
    identities = {uri, model_id}
    # В Models API URI модели без явного тега также публикуется с /latest.
    if '/' not in model_id:
        # Chat может опустить каталог после gpt://, даже когда он задан в
        # запросе и OpenAI-Project. Принимаем только тот же идентификатор.
        identities.update((uri + '/latest', model_id + '/latest',
                           'gpt://' + model_id, 'gpt://' + model_id + '/latest'))
    returned = body.get('model')
    if body.get('error'):
        raise ValueError('AI Studio вернула объект ошибки вместо результата Chat Completions.')
    if not isinstance(returned, str) or not returned:
        raise ValueError('В ответе Chat Completions отсутствует идентификатор модели.')
    if returned not in identities:
        # В журнал попадают только названия, содержащие ожидаемый идентификатор модели.
        suffix = ''
        if model_id.lower() in returned.lower() and re.fullmatch(r'[A-Za-z0-9./:+_-]{1,180}', returned):
            suffix = f' Получено: {returned}.'
        usage = body.get('usage')
        if isinstance(usage, dict):
            prompt, completion = usage.get('prompt_tokens'), usage.get('completion_tokens')
            if all(type(n) is int and 0 <= n <= 2**31 for n in (prompt, completion)):
                suffix += f' Счётчики ответа: вход {prompt}, выход {completion}.'
        raise ValueError('Идентификатор Chat Completions отличается от запрошенного.' + suffix)
    try:
        usage = body['usage']
        verified = verified_usage(policy, count_tokens(usage['prompt_tokens']),
                                  count_tokens(usage['completion_tokens']), count_tokens(usage['total_tokens']))
    except (KeyError, TypeError):
        raise ValueError('AI Studio не сообщила расход токенов.') from None
    choices = body.get('choices')
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        raise ProviderResponseError('Ожидался один ответ модели.', verified)
    message = choices[0].get('message')
    finish = choices[0].get('finish_reason')
    if not isinstance(message, dict) or message.get('role') != 'assistant' or message.get('tool_calls'):
        raise ProviderResponseError('Сервис модели вернул неожиданный тип сообщения.', verified)
    if message.get('refusal') or finish == 'content_filter':
        raise ProviderResponseError('Модель отклонила запрос.', verified)
    content = message.get('content')
    empty = content is None or isinstance(content, str) and not content.strip()
    if finish == 'length' or (finish == 'stop' and empty and verified['output_tokens'] == policy['max_tokens']):
        raise OutputLimitError(verified)
    if finish != 'stop' or not isinstance(content, str) or empty or not verified['output_tokens']:
        raise ProviderResponseError('Модель не завершила ответ.', verified)
    if policy.get('response_format') == 'prompt':
        # Снимаем только внешнее оформление целого ответа. Не ищем объект внутри текста.
        content = content.strip().removeprefix('\ufeff').strip()
        first, _, rest = content.partition('\n')
        if first.rstrip().lower() in ('```json', '```'):
            block, newline, last = rest.rpartition('\n')
            if newline and last.strip() == '```':
                content = block.strip()
    return {'content': content, **verified}


def chat_request(policy, system, task, schema):
    body = {'model': policy['model_uri'], 'stream': False, 'max_tokens': policy['max_tokens'],
            'temperature': policy['temperature']}
    mode = policy.get('response_format', 'json_schema')
    if mode == 'json_schema':
        body['response_format'] = {'type': mode, 'json_schema': {'name': 'blindspot', 'schema': schema}}
    else:
        if mode == 'json_object':
            body['response_format'] = {'type': mode}
        system += '\nReturn only a JSON object matching this schema: ' + json.dumps(schema, ensure_ascii=False)
        if mode == 'prompt':
            system += ('\nOutput exactly one JSON object, no Markdown, no code fences, no surrounding text. '
                       'Start with { and end with }. Use double quotes for every key and string. '
                       'Use Russian guillemets «» inside Russian sentences. No trailing commas. '
                       'Return the data, not the schema.')
    body['messages'] = [{'role': 'system', 'content': system}, {'role': 'user', 'content': task}]
    return body


class ProviderPreflightError(ValueError):
    """Диспетчер ещё не передавал платный запрос AI Studio."""
    before_send = True


def authorization(deadline):
    key_file = os.environ.get('BLINDSPOT_API_KEY_FILE')
    if key_file is not None:
        try:
            fd = os.open(key_file, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
            with os.fdopen(fd, 'rb') as stream:
                info = os.fstat(stream.fileno())
                if not stat.S_ISREG(info.st_mode) or info.st_mode & 0o077 or info.st_uid != os.geteuid():
                    raise ValueError
                raw = stream.read(16386)
            if not re.fullmatch(rb'[A-Za-z0-9._~+/=-]{1,16384}\n?', raw):
                raise ValueError
            return 'Api-Key ' + raw.rstrip(b'\n').decode('ascii')
        except (OSError, ValueError):
            raise ProviderPreflightError('Файл API-ключа недоступен или некорректен.') from None
    metadata = _request_json(TOKEN_URL, headers={'Metadata-Flavor': 'Google'}, deadline=deadline)
    token = metadata.get('access_token')
    if (not isinstance(token, str) or not re.fullmatch(r'[A-Za-z0-9._~+/=-]{1,16384}', token)
            or str(metadata.get('token_type')).lower() != 'bearer'
            or type(metadata.get('expires_in')) is not int or metadata['expires_in'] <= 0):
        raise ProviderPreflightError('Метаданные ВМ: отсутствует действующий IAM-токен сервисного аккаунта.')
    return 'Bearer ' + token


class YandexAPI:
    def __init__(self, policy, seed=None, *, money_limit, config_path=None):
        self.money_limit = money_limit
        self.policy = dict(policy)
        self.config_path = Path(config_path or os.environ.get('BLINDSPOT_MODEL_CONFIG', 'models/yandex.json'))

    def _check_operator_config(self, policy):
        check_language(policy)
        for config in operator_profiles(self.config_path.with_suffix('.d'), self.config_path):
            trusted = config['language']
            if any(trusted[key] != policy[key] for key in
                   ('model_uri', 'model_version', 'context_tokens', 'input_rub_per_1k', 'output_rub_per_1k')):
                continue
            if (trusted.get('api', 'text_generation') != policy.get('api', 'text_generation')
                    or trusted.get('response_format', 'json_schema') != policy.get('response_format', 'json_schema')):
                continue
            if type(self.money_limit) not in (int, float) or not 0 < self.money_limit <= config['money_limit']:
                continue
            if all(policy[key] <= trusted[key] for key in ('max_tokens', 'max_calls', 'retries', 'call_seconds')):
                return
        raise ValueError('Модель, тариф или лимиты не совпадают с настройками оператора на ВМ.')

    def preflight(self, event):
        policy = self.policy
        if 'max_output_tokens' in event:
            policy = {**policy, 'max_tokens': event['max_output_tokens']}
        try:
            self._check_operator_config(policy)
        except ValueError as error:
            raise ProviderPreflightError(str(error)) from None
        if event.get('role') not in ('researcher', 'critic', 'result_critic'):
            raise ProviderPreflightError('Неизвестная роль облачной модели.')
        if event.get('model_uri', policy['model_uri']) != policy['model_uri']:
            raise ProviderPreflightError('URI запроса не совпадает с регламентом.')
        return policy

    def generate(self, event, overall_deadline):
        policy = self.preflight(event)
        deadline = min(event['deadline'], overall_deadline, time.time() + policy['call_seconds'])
        submitted = False
        try:
            with request_deadline(deadline):
                prompt = event['prompt']
                task = json.dumps({'context': prompt['context'], 'task': prompt['task']},
                                  ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                chat = policy.get('api') == 'chat'
                if chat:
                    body = chat_request(policy, prompt['system'], task, event['schema'])
                else:
                    body = {'modelUri': policy['model_uri'],
                            'completionOptions': {'stream': False, 'temperature': policy['temperature'],
                                                  'maxTokens': str(policy['max_tokens'])},
                            'messages': [{'role': 'system', 'text': prompt['system']},
                                         {'role': 'user', 'text': task}],
                            'jsonSchema': {'schema': event['schema']}}
                data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
                auth = authorization(deadline)
                remaining(deadline)
                headers = {'Content-Type': 'application/json', 'Authorization': auth,
                           'x-data-logging-enabled': 'false'}
                if chat:
                    headers['OpenAI-Project'] = policy['model_uri'].split('/')[2]
                submitted = True
                response = _request_json(CHAT_URL if chat else COMPLETION_URL, data=data, deadline=deadline,
                                         headers=headers)
                return chat_result(response, policy) if chat else completion_result(response, policy)
        except (ValueError, OSError) as error:
            if submitted:
                raise
            raise ProviderPreflightError(str(error)) from None

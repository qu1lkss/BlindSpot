"""Синхронный REST-адаптер доверенного диспетчера на Linux-ВМ."""
from contextlib import contextmanager
import json
import math
import os
from pathlib import Path
import re
import signal
import ssl
import sys
import time
from http.client import HTTPException
from urllib.error import HTTPError, URLError
from urllib.request import (
    HTTPRedirectHandler, HTTPSHandler, ProxyHandler, Request, build_opener,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blindspot.cloud_contract import (
    CONTEXT_TOKENS, MODEL_URI_PATTERN, MODEL_VERSION_PATTERN, UNKNOWN_VERSIONS,
)

TOKEN_URL = 'http://169.254.169.254/computeMetadata/v1/instance/service-accounts/default/token'
COMPLETION_URL = 'https://ai.api.cloud.yandex.net/foundationModels/v1/completion'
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


def check_language(settings):
    """Проверка регламента без зависимостей Python-окружения контейнера."""
    if settings.get('transport') != 'yandex_ai_studio' or settings.get('prompt_version') != '3':
        raise ValueError('Для запуска нужен облачный регламент и версия шаблона 3.')
    uri, version = settings.get('model_uri'), settings.get('model_version')
    if not isinstance(uri, str) or not re.fullmatch(MODEL_URI_PATTERN, uri):
        raise ValueError('Укажите URI поддерживаемой языковой модели.')
    if (not isinstance(version, str) or not re.fullmatch(MODEL_VERSION_PATTERN, version)
            or version.lower() in UNKNOWN_VERSIONS):
        raise ValueError('Требуется конкретная версия из поля modelVersion ответа сервиса.')
    limits = {'max_calls': (2, 200), 'retries': (0, 2), 'call_seconds': (1, 300),
              'max_tokens': (64, 2048), 'context_tokens': (CONTEXT_TOKENS, CONTEXT_TOKENS)}
    for key, (low, high) in limits.items():
        value = settings.get(key)
        if type(value) is not int or not low <= value <= high:
            raise ValueError(f'Недопустимый предел {key}.')
    temperature = settings.get('temperature')
    if type(temperature) not in (int, float) or not 0 <= temperature <= 1:
        raise ValueError('Недопустимая температура генерации.')
    for key in ('input_rub_per_1k', 'output_rub_per_1k'):
        value = settings.get(key)
        if type(value) not in (int, float) or not 0 < value <= 1_000_000:
            raise ValueError('Требуется положительный тариф за 1000 токенов.')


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
    if (not 0 < input_tokens <= policy['context_tokens'] or not 0 <= output_tokens <= policy['max_tokens']
            or total != input_tokens + output_tokens or total > policy['context_tokens']):
        raise ValueError('Сервис модели: расход токенов не согласуется с пределами запроса.')
    verified = {'model_uri': policy['model_uri'], 'model_version': version,
                'input_tokens': input_tokens, 'output_tokens': output_tokens}
    try:
        alternatives = result['alternatives']
        if not isinstance(alternatives, list) or len(alternatives) != 1:
            raise ProviderResponseError('Сервис модели: ожидалась одна альтернатива.', verified)
        item = alternatives[0]
        if item['status'] != 'ALTERNATIVE_STATUS_FINAL':
            raise ProviderResponseError('Сервис модели: ответ не завершён или отклонён.', verified)
        message = item['message']
        if set(message) != {'role', 'text'} or message['role'] != 'assistant':
            raise ProviderResponseError('Сервис модели: ожидалось текстовое сообщение ассистента.', verified)
        content = message['text']
        if not isinstance(content, str) or not content.strip() or output_tokens == 0:
            raise ProviderResponseError('Сервис модели: отсутствует итоговый текст или расход на его генерацию.', verified)
    except (TypeError, KeyError):
        raise ProviderResponseError('Сервис модели: некорректная структура ответа.', verified) from None
    return {'content': content, **verified}


class ProviderPreflightError(ValueError):
    """Диспетчер ещё не передавал платный запрос AI Studio."""
    before_send = True


class YandexAPI:
    def __init__(self, policy, seed=None, *, money_limit, config_path=None):
        self.money_limit = money_limit
        self.policy = dict(policy)
        self.config_path = Path(config_path or os.environ.get('BLINDSPOT_MODEL_CONFIG', 'models/yandex.json'))

    def _check_operator_config(self):
        check_language(self.policy)
        try:
            config = json.loads(self.config_path.read_bytes())
            trusted = config['language']
            check_language(trusted)
        except (ValueError, KeyError, TypeError, AttributeError, OSError):
            raise ValueError('Регламент оператора на ВМ недоступен или некорректен.') from None
        operator_limit = config.get('money_limit')
        if (config.get('paid') is not True or type(operator_limit) not in (int, float)
                or type(self.money_limit) not in (int, float)
                or not 0 < self.money_limit <= operator_limit <= 1_000_000_000):
            raise ValueError('Денежный предел отсутствует или превышает предел оператора.')
        for key in ('model_uri', 'model_version', 'input_rub_per_1k', 'output_rub_per_1k'):
            if trusted[key] != self.policy[key]:
                raise ValueError(f'Параметр {key} не совпадает с регламентом оператора.')
        for key in ('max_tokens', 'max_calls', 'retries', 'call_seconds'):
            if self.policy[key] > trusted[key]:
                raise ValueError(f'Параметр {key} превышает предел оператора.')

    def preflight(self, event):
        try:
            self._check_operator_config()
        except ValueError as error:
            raise ProviderPreflightError(str(error)) from None
        if event.get('role') not in ('researcher', 'critic', 'result_critic'):
            raise ProviderPreflightError('Неизвестная роль облачной модели.')
        if event.get('model_uri', self.policy['model_uri']) != self.policy['model_uri']:
            raise ProviderPreflightError('URI запроса не совпадает с регламентом.')

    def generate(self, event, overall_deadline):
        self.preflight(event)
        deadline = min(event['deadline'], overall_deadline, time.time() + self.policy['call_seconds'])
        submitted = False
        try:
            with request_deadline(deadline):
                prompt = event['prompt']
                task = json.dumps({'context': prompt['context'], 'task': prompt['task']},
                                  ensure_ascii=False, allow_nan=False, separators=(',', ':'))
                body = {'modelUri': self.policy['model_uri'],
                        'completionOptions': {'stream': False, 'temperature': self.policy['temperature'],
                                              'maxTokens': str(self.policy['max_tokens'])},
                        'messages': [{'role': 'system', 'text': prompt['system']},
                                     {'role': 'user', 'text': task}],
                        'jsonSchema': {'schema': event['schema']}}
                data = json.dumps(body, ensure_ascii=False, allow_nan=False).encode()
                metadata = _request_json(TOKEN_URL, headers={'Metadata-Flavor': 'Google'}, deadline=deadline)
                token = metadata.get('access_token')
                if (not isinstance(token, str) or not re.fullmatch(r'[A-Za-z0-9._~+/=-]{1,16384}', token)
                        or str(metadata.get('token_type')).lower() != 'bearer'
                        or type(metadata.get('expires_in')) is not int or metadata['expires_in'] <= 0):
                    raise ValueError('Метаданные ВМ: отсутствует действующий IAM-токен сервисного аккаунта.')
                remaining(deadline)
                submitted = True
                response = _request_json(COMPLETION_URL, data=data, deadline=deadline,
                                         headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + token,
                                                  'x-data-logging-enabled': 'false'})
                return completion_result(response, self.policy)
        except (ValueError, OSError) as error:
            if submitted:
                raise
            raise ProviderPreflightError(str(error)) from None

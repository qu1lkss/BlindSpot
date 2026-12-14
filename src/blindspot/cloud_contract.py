"""Общие ограничения протоколов AI Studio для диспетчера и контроллера."""

import json
import re

MODEL_URI_PATTERN = r"^gpt://[a-z0-9][a-z0-9-]{0,62}/[A-Za-z0-9][A-Za-z0-9._+-]{0,127}(/[A-Za-z0-9][A-Za-z0-9._+-]{0,127})?$"
MODEL_VERSION_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9._:+-]{0,127}$"
UNKNOWN_VERSIONS = {"unknown", "latest", "rc", "unspecified", "none", "null", "deprecated"}
CONTEXT_TOKENS = 32768  # Регламенты TextGeneration первой версии.
MAX_CONTEXT = 16_777_216
MAX_GENERATION = 65_536


def check_model(uri, version, api, response_format, context_tokens, max_tokens):
    if not isinstance(uri, str) or not re.fullmatch(MODEL_URI_PATTERN, uri):
        raise ValueError('Укажите URI вида gpt://каталог/модель из Yandex AI Studio.')
    if (not isinstance(version, str) or not re.fullmatch(MODEL_VERSION_PATTERN, version)
            or version.lower() in UNKNOWN_VERSIONS):
        raise ValueError('Укажите конкретную версию модели.')
    if api not in ('text_generation', 'chat'):
        raise ValueError('Неизвестный API генерации текста.')
    if response_format not in ('json_schema', 'json_object', 'prompt'):
        raise ValueError('Неизвестный формат ответа модели.')
    if api == 'chat' and version != uri.rsplit('/', 1)[-1]:
        raise ValueError('Для Chat Completions используйте версионный идентификатор из URI модели.')
    if api == 'text_generation' and response_format != 'json_schema':
        raise ValueError('Для TextGeneration нужен формат json_schema.')
    if type(context_tokens) is not int or not 1 <= context_tokens <= MAX_CONTEXT:
        raise ValueError('Укажите размер контекста модели в токенах.')
    if type(max_tokens) is not int or not 64 <= max_tokens <= MAX_GENERATION or max_tokens >= context_tokens:
        raise ValueError('Предел ответа должен быть меньше размера контекста модели.')


def check_language(settings):
    """Проверка регламента без зависимостей Python-окружения контейнера."""
    if settings.get('transport') != 'yandex_ai_studio' or settings.get('prompt_version') != '3':
        raise ValueError('Для запуска нужен облачный регламент и версия шаблона 3.')
    check_model(settings.get('model_uri'), settings.get('model_version'), settings.get('api', 'text_generation'),
                settings.get('response_format', 'json_schema'), settings.get('context_tokens'), settings.get('max_tokens'))
    limits = {'max_calls': (2, 200), 'retries': (0, 2), 'call_seconds': (1, 300)}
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


def operator_profiles(directory, legacy=None):
    """Читаем только отдельные профили с установленными оператором тарифами."""
    paths = sorted(directory.glob('*.json'))
    if legacy is not None and legacy.is_file():
        paths.append(legacy)
    for path in paths:
        if path != legacy and (path.is_symlink() or not path.is_file()):
            continue
        try:
            config = json.loads(path.read_bytes())
            check_language(config['language'])
            limit = config['money_limit']
            if config.get('paid') is True and type(limit) in (int, float) and 0 < limit <= 1_000_000_000:
                yield config
        except (ValueError, KeyError, TypeError, AttributeError, OSError, RecursionError):
            continue

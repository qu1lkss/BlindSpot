"""Выбор операторского профиля для неизменяемой версии исследования."""
import hashlib
import json

from .cloud_contract import operator_profiles
from .input_schema import LanguagePolicy, read_input_json
from .storage import StudyError


def _profiles(directory):
    for config in operator_profiles(directory):
        try:
            language = LanguagePolicy.model_validate(config['language']).model_dump()
        except ValueError:
            continue
        settings = {'paid': True, 'language': language, 'money_limit': config['money_limit']}
        # Устаревший выбор в открытой форме не должен применить новый тариф или бюджет.
        key = hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()
        yield key, settings


def available_profiles(directory):
    return [{'id': key, 'model': profile['language']['model_uri'].split('/', 3)[-1],
             'money_limit': profile['money_limit'], 'max_calls': profile['language']['max_calls']}
            for key, profile in _profiles(directory)]


def apply_profile(path, directory, selected):
    settings = next((value for key, value in _profiles(directory) if key == selected), None)
    if settings is None:
        raise StudyError(409, 'profile_changed', 'Настройки модели изменились. Заново откройте форму исследования.')
    if path.stat().st_size > 1024 * 1024:
        raise StudyError(422, 'invalid_policy', 'Для выбора модели нужен регламент до 1 МиБ.', 'policy')
    try:
        policy = read_input_json(path)
        if not isinstance(policy, dict):
            raise ValueError
        limit = policy.get('money_limit')
        if limit is not None:
            if type(limit) not in (float, int) or not 0 < limit <= 1_000_000_000:
                raise ValueError
            settings['money_limit'] = min(limit, settings['money_limit'])
        data = json.dumps({**policy, **settings}, allow_nan=False, sort_keys=True)
    except (ValueError, RecursionError):
        raise StudyError(422, 'invalid_policy', 'Проверьте JSON регламента и лимит расходов.', 'policy') from None
    path.write_text(data, encoding='utf-8')

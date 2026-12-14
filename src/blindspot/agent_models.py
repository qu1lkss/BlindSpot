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


def _summary(key, profile):
    language = profile['language']
    # Для одного опыта нужны как минимум Исследователь и Критик.
    # Из 80 мест поискового регламента одно занимает базовый расчёт.
    return {'id': key, 'model': language['model_uri'].split('/', 3)[-1],
            'money_limit': profile['money_limit'], 'max_calls': language['max_calls'],
            'search_trials': min(79, language['max_calls'] // 2)}


def available_profiles(directory):
    return [_summary(key, profile) for key, profile in _profiles(directory)]


def _repeat_profile(policy, profile):
    if not policy.get('paid') or not policy.get('language'):
        return None
    try:
        previous = LanguagePolicy.model_validate(policy['language']).model_dump()
    except ValueError:
        return None
    current = profile['language']
    if (current == previous or current['max_calls'] < previous['max_calls']
            or current['max_tokens'] < previous['max_tokens']
            or profile['money_limit'] < policy['money_limit']
            or current != {**previous, 'max_calls': current['max_calls'], 'max_tokens': current['max_tokens']}):
        return None
    if current['max_calls'] == previous['max_calls']:
        return {**profile, 'money_limit': policy['money_limit']}
    return profile


def repeat_budget(policy, directory):
    """Для повтора можно увеличить число запросов и длину ответа при прежней модели и тарифах."""
    for key, profile in _profiles(directory):
        settings = _repeat_profile(policy, profile)
        if settings:
            return {**_summary(key, settings), 'max_tokens': settings['language']['max_tokens']}
    return None


def set_confirmation_limit(path, limit):
    """Изменить локальный бюджет F2 только в регламенте создаваемой версии."""
    if type(limit) is not int or not 1 <= limit <= 20:
        raise StudyError(422, 'invalid_confirmation_limit', 'Число условий F2 должно быть от 1 до 20.')
    if path.stat().st_size > 1024 * 1024:
        raise StudyError(422, 'invalid_policy', 'Для выбора лимита нужен регламент до 1 МиБ.', 'policy')
    try:
        policy = read_input_json(path)
        search, total = policy['search_experiments'], policy['max_experiments']
        if type(search) is not int or not 1 <= search <= 80 or type(total) is not int or not 1 <= total <= 100:
            raise ValueError
        policy.update(max_candidates=limit, confirmation_experiments=limit,
                      max_experiments=max(total, search + limit))
        data = json.dumps(policy, allow_nan=False, sort_keys=True)
    except (ValueError, KeyError, TypeError, RecursionError):
        raise StudyError(422, 'invalid_policy', 'Проверьте регламент и лимиты опытов.', 'policy') from None
    path.write_text(data, encoding='utf-8')


def apply_profile(path, directory, selected, *, expand_search=False, repeat=False):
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
        if repeat:
            settings = _repeat_profile(policy, settings)
            if settings is None:
                raise StudyError(409, 'profile_changed', 'Профиль не подходит для повтора этого исследования.')
            expand_search = settings['language']['max_calls'] > LanguagePolicy.model_validate(policy['language']).max_calls
        elif limit is not None:
            if type(limit) not in (float, int) or not 0 < limit <= 1_000_000_000:
                raise ValueError
            settings['money_limit'] = min(limit, settings['money_limit'])
        if expand_search:
            search, total, confirmation = (policy.get(k) for k in
                                           ('search_experiments', 'max_experiments', 'confirmation_experiments'))
            if not all(type(n) is int for n in (search, total, confirmation)):
                raise ValueError
            search = max(search, 1 + _summary(selected, settings)['search_trials'])
            policy.update(search_experiments=search, max_experiments=max(total, search + confirmation))
        data = json.dumps({**policy, **settings}, allow_nan=False, sort_keys=True)
    except (ValueError, RecursionError):
        raise StudyError(422, 'invalid_policy', 'Проверьте JSON регламента и лимит расходов.', 'policy') from None
    path.write_text(data, encoding='utf-8')

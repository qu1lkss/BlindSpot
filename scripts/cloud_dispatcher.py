"""Доверенная сторона протокола поиска. Содержимое stdout контейнера в API не пересылается."""
import json
import math
from time import time
from uuid import UUID

from pydantic import ValidationError

from blindspot.language import ReplyConstraintError, build_request, parse_reply, local_reply
from blindspot.search_round import critic_task
from blindspot.segment_reviews import GUIDED


def reply_diagnostic(error, schema):
    """Сохраняем причину без содержимого непроверенного ответа."""
    if isinstance(error, ValidationError):
        issue = error.errors(include_input=False, include_context=False)[0]
        if issue['type'] == 'json_invalid':
            return 'Модель вернула некорректный JSON.'
        field = next(iter(issue['loc']), None)
        if field in schema.get('properties', {}):
            return f'Некорректный ответ модели. Поле {field} ({issue["type"]}).'
    if isinstance(error, json.JSONDecodeError):
        return f'Некорректный JSON. Строка {error.lineno}, позиция {error.colno}.'
    if isinstance(error, ReplyConstraintError):
        return str(error)
    return 'Некорректная структура ответа модели.'


class CloudRound:
    def __init__(self, plan, api, budget, task_id):
        self.plan = plan
        self.api = api
        self.budget = budget
        self.task_id = task_id
        self.proposal = None
        self.review = None
        self.closed = False
        self.source_ids = None
        self.invalid_reply = False

    def outcome(self, result):
        # Только доверенный диспетчер может разрешить пропуск шага.
        if result.get('status') == 'invalid_reply':
            raise ValueError('Неожиданный статус поискового контейнера.')
        if self.invalid_reply and result.get('status') == 'error' and not result.get('decision_id'):
            return {'status': 'invalid_reply'}
        return result

    def context(self, ids):
        sources = self.plan['sources']
        needed = {'passport:' + self.plan['feature'], 'method:' + self.plan['method']}
        for link in self.plan['payload'].get('links', ()):
            needed.update(('passport:' + link['feature'], link['source']))
        if self.plan['review']:
            needed.add(self.plan['review']['required_source'])
        if (not isinstance(ids, list) or len(ids) > 16 or not all(isinstance(i, str) for i in ids)
                or len(set(ids)) != len(ids) or not needed <= set(ids) <= sources.keys()
                or not any(sources[i]['kind'] in ('experiment', 'baseline') for i in ids)
                or self.source_ids is not None and ids != self.source_ids):
            raise ValueError('Неверный набор ссылок на источники F1.')
        self.source_ids = ids
        # origin остаётся в локальном журнале. Не передаём запрос FTS, пути и происхождение.
        fragments = [{k: sources[i][k] for k in ('id', 'version', 'kind', 'text')} for i in ids]
        return {'feature': self.plan['feature'], 'method': self.plan['method'], 'fragments': fragments}

    def task(self, role, critic_message):
        research = self.plan['payload']
        review = self.plan['review']
        if role == 'result_critic' and review and self.review is None and self.proposal is None:
            return review
        if role == 'researcher' and self.proposal is None:
            if review:
                if self.review is None:
                    # При повторе работник может сослаться на уже сохранённую оценку.
                    saved = self.budget('get', {'id': str(UUID(critic_message))})
                    if (saved['role'] != 'result_critic' or saved['status'] != 'ok'
                            or saved['prompt']['task'] != review):
                        raise ValueError('Оценка относится к другому результату F1.')
                    self.review = saved
                if self.review['id'] != critic_message or self.review['response']['decision'] != 'refine':
                    raise ValueError('Критик не разрешил уточнение.')
                followup = {**research, 'feedback': self.review['response']['feedback'], 'critic_message': critic_message}
                if review.get('strategy') == GUIDED:
                    followup['refine_choice'] = self.review['response']['refine_choice']
                return followup
            if critic_message == research['critic_message']:
                return research
        if role == 'critic' and self.proposal is not None:
            return critic_task(self.proposal, research)
        raise ValueError('Роль не соответствует этапу поиска.')

    def generate(self, event, overall_deadline):
        self.invalid_reply = False
        if self.closed or not self.plan or event.get('type') != 'model_request' or set(event) != {'type', 'id', 'role', 'deadline', 'sources', 'critic_message'}:
            raise ValueError('Недопустимое задание поискового контейнера.')
        call_id = str(UUID(event['id']))
        role = event['role']
        if type(event['deadline']) not in (int, float) or not math.isfinite(event['deadline']):
            raise ValueError('Некорректный срок обращения.')
        deadline = min(event['deadline'], overall_deadline)
        context = self.context(event['sources'])
        task = self.task(role, event['critic_message'])
        prompt, schema = build_request(role, context, task)
        sources = [{k: self.plan['sources'][i][k] for k in ('id', 'version', 'origin')} for i in self.source_ids]
        automatic = local_reply(role, task)
        if automatic is not None:
            raw = json.dumps(automatic, ensure_ascii=False)
            parsed = parse_reply(role, raw, context, task, schema)
            self.budget('record_local', dict(id=call_id, task_id=self.task_id, role=role, deadline=deadline,
                         sources=sources, prompt=prompt, task=task, response=parsed))
            if role == 'researcher':
                self.proposal = parsed
            else:
                self.closed = True
            return raw
        reservation = self.budget('reserve', {'id': call_id, 'role': role, 'deadline': deadline,
                                  'task_id': self.task_id, 'sources': sources, 'prompt': prompt, 'schema': schema})
        deadline = min(deadline, reservation['deadline'])
        settle = {'id': call_id, 'outcome': 'error'}
        if role == 'result_critic':
            settle['experiment_id'] = task['required_source'].removeprefix('experiment:')
        try:
            if time() >= deadline:
                raise TimeoutError('Истёк срок обращения.')
            answer = self.api.generate({'role': role, 'prompt': prompt, 'schema': schema, 'deadline': deadline,
                                        'max_output_tokens': reservation['max_output_tokens']}, deadline)
            settle.update({k: answer[k] for k in ('model_uri', 'model_version', 'input_tokens', 'output_tokens')})
            if time() >= deadline:
                raise TimeoutError('Получен просроченный ответ языковой модели.')
            try:
                parsed = parse_reply(role, answer['content'], context, task, schema)
            except (ValueError, KeyError, TypeError) as error:
                settle['error_code'] = 'invalid_reply'
                raise ValueError(reply_diagnostic(error, schema)) from error
            settle.update(outcome='ok', response=parsed)
        except (ValueError, TimeoutError, OSError) as error:
            # Ошибки адаптера содержат только безопасную диагностику.
            settle.update(getattr(error, 'usage', {}))
            if getattr(error, 'error_code', None) == 'output_limit':
                settle['error_code'] = 'output_limit'
            settle['reason'] = str(error)
            if getattr(error, 'before_send', False):
                settle['before_send'] = True
        saved = self.budget('settle', settle)
        if saved['status'] != 'ok' or time() >= deadline:
            # Ошибки транспорта, версии, учёта и тайм-ауты по-прежнему останавливают поиск.
            self.invalid_reply = (saved.get('error_code') in ('invalid_reply', 'output_limit')
                                  and saved['status'] == 'error'
                                  and saved.get('billing') == 'usage' and time() < deadline)
            raise ValueError(saved.get('reason') or 'Срок обращения истёк.')
        if role == 'researcher':
            self.proposal = parsed
        elif role == 'result_critic':
            self.review = saved
            self.closed = parsed['decision'] == 'stop'
        else:
            self.closed = True
        return answer['content']

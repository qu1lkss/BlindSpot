"""Controller-owned ledger for paid AI Studio requests. The search worker cannot mount it."""

import hashlib
import json
import math
import os
import sys
from fractions import Fraction
from pathlib import Path
from time import time
from uuid import UUID

from .knowledge import _json
from .storage import StudyError, StudyStore


def install(db):
    db.execute("""
        CREATE TABLE IF NOT EXISTS model_call (
            research_id TEXT NOT NULL REFERENCES research(id), id TEXT NOT NULL,
            accounted_microrub INTEGER NOT NULL CHECK(accounted_microrub >= 0),
            decision_id TEXT, experiment_id TEXT, record TEXT NOT NULL,
            PRIMARY KEY(research_id, id))
    """)


def _uuid(value):
    try:
        return str(UUID(value))
    except (AttributeError, TypeError, ValueError):
        raise ValueError('Неверный идентификатор обращения.') from None


def _amount(input_tokens, output_tokens, rates):
    # Prices per 1,000 tokens; round every call up to the next millionth of a ruble.
    total = (input_tokens * Fraction(str(rates['input_rub_per_1k']))
             + output_tokens * Fraction(str(rates['output_rub_per_1k']))) * 1000
    return math.ceil(total)


def _policy(store, db, study):
    from .input_schema import Policy

    row = db.execute("""SELECT sha256 FROM artifact WHERE research_id=? AND id='policy.json'
                        AND kind='input' AND path='inputs/policy.json' AND ready=1""", (study,)).fetchone()
    data = (store.versions / study / 'inputs/policy.json').read_bytes()
    if not row or hashlib.sha256(data).hexdigest() != row[0]:
        raise ValueError('Контрольная сумма регламента расходится.')
    try:
        policy = Policy.model_validate(json.loads(data))
    except ValueError:
        raise ValueError('Неверный регламент платной модели.') from None
    if (not policy.paid or not policy.money_limit or not policy.language
            or policy.language.transport != 'yandex_ai_studio'):
        raise ValueError('Платные обращения к языковой модели не разрешены регламентом.')
    return policy


def _snapshot(db, study):
    return db.execute("""SELECT COUNT(*), COALESCE(SUM(accounted_microrub),0)
                         FROM model_call WHERE research_id=?""", (study,)).fetchone()


def totals(db, study):
    calls, cost = _snapshot(db, study)
    return {'calls_used': calls, 'accounted_microrub': cost}


def _record(row):
    result = json.loads(row['record'])
    result['accounted_microrub'] = row['accounted_microrub']
    if row['decision_id']:
        result['decision_id'] = row['decision_id']
    if row['experiment_id']:
        result['experiment_id'] = row['experiment_id']
    return result


def _load(db, study, call):
    row = db.execute('SELECT * FROM model_call WHERE research_id=? AND id=?', (study, call)).fetchone()
    if row is None:
        raise ValueError('Обращение не зарегистрировано диспетчером.')
    return _record(row)


def get_call(store, study, call_id):
    with store.connection() as db:
        return _load(db, study, _uuid(call_id))


def events(db, study):
    return [_record(row) for row in db.execute(
        'SELECT * FROM model_call WHERE research_id=? ORDER BY rowid', (study,))]


def _search_deadline(db, study, task_id, deadline):
    if StudyStore.row(db, study)['stage'] != 'поиск':
        raise ValueError('Поиск остановлен или недоступен.')
    if task_id:
        task = db.execute('SELECT status,deadline FROM search_job WHERE research_id=? AND id=?',
                          (study, task_id)).fetchone()
        if task:
            if task['status'] != 'выполняется':
                raise ValueError('Задание поиска остановлено или недоступно.')
            deadline = min(deadline, task['deadline'])
    return deadline


def reserve(store, study, body):
    """Called after prompt validation, before handing any request to the HTTPS transport."""
    call = _uuid(body['id'])
    if body['role'] not in ('researcher', 'critic', 'result_critic'):
        raise ValueError('Неизвестная роль модели.')
    task_id = _uuid(body['task_id']) if body.get('task_id') else None
    deadline = body['deadline']
    if type(deadline) not in (int, float) or not math.isfinite(deadline):
        raise ValueError('Неверный срок обращения.')
    sources = body['sources']
    if not isinstance(sources, list) or not sources or any(
            not isinstance(s, dict) or set(s) != {'id', 'version', 'origin'}
            or not all(isinstance(v, str) and v for v in s.values()) for s in sources):
        raise ValueError('Нужны идентификаторы, версии и происхождение источников.')
    prompt, schema = body['prompt'], body['schema']
    if not isinstance(prompt, dict) or not isinstance(schema, dict):
        raise ValueError('Нужны проверенный контекст и схема роли.')

    with store.connection(write=True) as db:
        deadline = _search_deadline(db, study, task_id, deadline)
        policy = _policy(store, db, study)
        model = policy.language
        base = db.execute("""SELECT MIN(started), MIN(finished) FROM experiment
                             WHERE research_id=? AND kind='baseline' AND status='сохранён'""", (study,)).fetchone()
        if base[1] is None:
            raise ValueError('Базовый опыт не завершён.')
        used = db.execute("SELECT COUNT(*) FROM experiment WHERE research_id=?", (study,)).fetchone()[0]
        if body['role'] != 'result_critic' and used >= min(policy.max_experiments, policy.search_experiments):
            raise ValueError('Исчерпан бюджет поисковых опытов.')
        now = time()
        deadline = min(deadline, base[0] + policy.seconds.total, base[1] + policy.seconds.search,
                       now + model.call_seconds)
        if deadline <= now:
            raise ValueError('Истёк срок поиска.')
        if db.execute('SELECT 1 FROM model_call WHERE research_id=? AND id=?', (study, call)).fetchone():
            # A lost RPC acknowledgement cannot authorize sending the same paid request again.
            raise ValueError('Обращение уже зарезервировано.')
        rates = {'input_rub_per_1k': model.input_rub_per_1k, 'output_rub_per_1k': model.output_rub_per_1k}
        charge = _amount(model.context_tokens, model.max_tokens, rates)
        calls, cost = _snapshot(db, study)
        limit = math.floor(Fraction(str(policy.money_limit)) * 1_000_000)
        if calls >= model.max_calls or cost + charge > limit or cost + charge > 2**63 - 1:
            raise ValueError('Исчерпан лимит обращений или денежный бюджет на вызовы модели.')
        experiment = None
        if body['role'] == 'result_critic':
            parent = db.execute('SELECT record FROM search_receipt WHERE research_id=? AND id=?',
                                (study, prompt['task']['parent'])).fetchone()
            prior = json.loads(parent[0]) if parent else {}
            experiment = prior.get('experiment_id')
            if (not experiment or prior.get('status') != 'completed'
                    or prompt['task'].get('required_source') != 'experiment:' + experiment):
                raise ValueError('Для оценки нужен опубликованный опыт F1 текущего исследования.')
        record = {'id': call, 'role': body['role'], 'started': now, 'deadline': deadline,
                  'task_id': task_id, 'status': 'reserved', 'reason': 'Нет подтверждённого исхода. Полный резерв учтён.',
                  'accounted_microrub': charge, 'reserved_microrub': charge, 'billing': 'upper_bound',
                  'model_uri': model.model_uri, 'expected_model_version': model.model_version,
                  'api': model.api, 'response_format': model.response_format,
                  'max_input_tokens': model.context_tokens, 'max_output_tokens': model.max_tokens,
                  'rates': rates, 'generation': {'temperature': model.temperature, 'max_tokens': model.max_tokens},
                  'prompt_version': model.prompt_version, 'prompt': prompt, 'schema': schema,
                  'sources': sources, 'request_sha256': hashlib.sha256(_json([prompt, schema]).encode()).hexdigest()}
        db.execute('INSERT INTO model_call(research_id,id,accounted_microrub,record,experiment_id) VALUES (?,?,?,?,?)',
                   (study, call, charge, _json(record), experiment))
        return _load(db, study, call)


def settle(store, study, body):
    """Consume a reservation exactly once. An unknown outcome keeps its full charge."""
    call = _uuid(body['id'])
    with store.connection(write=True) as db:
        record = _load(db, study, call)
        try:
            deadline = _search_deadline(db, study, record.get('task_id'), record['deadline'])
            expired = deadline <= time()
        except ValueError:
            expired = True
        if record['status'] != 'reserved':
            if expired and record['status'] == 'ok':
                raise ValueError('Срок использования ответа истёк или поиск остановлен.')
            return record
        now = time()
        cost = record['reserved_microrub']
        reason = None
        model_uri = body.get('model_uri')
        version = body.get('model_version')
        incoming, outgoing = body.get('input_tokens'), body.get('output_tokens')
        if not (model_uri == record['model_uri'] and version == record['expected_model_version']):
            reason = 'Отсутствует подтверждение идентификатора и версии модели.'
        elif not (type(incoming) is int and 0 < incoming <= record['max_input_tokens']
                  and type(outgoing) is int and 0 < outgoing <= record['max_output_tokens']
                  and incoming + outgoing <= record['max_input_tokens']):
            reason = 'Ответ не содержит достоверного расхода токенов.'
        else:
            cost = _amount(incoming, outgoing, record['rates'])
            record.update(input_tokens=incoming, output_tokens=outgoing, model_version=version, billing='usage')
        if (body.get('outcome') == 'error' and body.get('before_send') is True
                and incoming is None and outgoing is None and model_uri is None and version is None):
            # Only the trusted VM transport may attest that completion was never sent.
            cost = 0
            record['billing'] = 'not_sent'
        if body.get('outcome') != 'ok':
            reason = body.get('reason') or 'Не удалось вызвать языковую модель.'
        elif expired or now >= record['deadline']:
            reason = 'Ответ получен после срока или после остановки поиска.'
        elif not isinstance(body.get('response'), dict):
            reason = 'Отсутствует проверенный ответ роли.'
        record.update(status='error' if reason else 'ok', elapsed=now - record['started'],
                      finished=now, accounted_microrub=cost)
        if reason:
            record['reason'] = str(reason)[:400]
        else:
            record.pop('reason', None)
            record['response'] = body['response']
        db.execute('UPDATE model_call SET record=?,accounted_microrub=? WHERE research_id=? AND id=?',
                   (_json(record), cost, study, call))
        return _load(db, study, call)


def bind_decision(db, study, admission):
    """Reject results that cannot be traced to validated responses in this study."""
    ids = admission['call_ids']
    if not isinstance(ids, list) or not ids or len(set(ids)) != len(ids):
        raise ValueError('Неверный список обращений модели в решении.')
    calls = [_load(db, study, _uuid(call)) for call in ids]
    if any(c.get('decision_id') for c in calls):
        raise ValueError('Обращение уже связано с другим решением.')
    accepted = [c for c in calls if c['status'] == 'ok']
    if ([c['role'] for c in accepted] != ['researcher', 'critic']
            or accepted[0]['response'] != admission['proposal']
            or accepted[1]['response'] != admission['critique']
            or accepted[1]['id'] != admission['critic_call_id']
            or accepted[0]['task_id'] != accepted[1]['task_id']
            or accepted[0]['sources'] != accepted[1]['sources']
            or accepted[1]['prompt']['task'].get('proposal') != admission['proposal']):
        raise ValueError('Предложение или решение Критика расходится с журналом диспетчера.')
    db.executemany('UPDATE model_call SET decision_id=?, experiment_id=? WHERE research_id=? AND id=?',
                   [(admission['decision_id'], admission['experiment_id'], study, c['id']) for c in calls])


if __name__ == '__main__':
    store = StudyStore(Path(os.environ['BLINDSPOT_DATA']))
    try:
        action, study = sys.argv[1:]
        body = json.load(sys.stdin)
        if action == 'get':
            result = get_call(store, study, body['id'])
        elif action == 'reserve':
            result = reserve(store, study, body)
        elif action == 'settle':
            result = settle(store, study, body)
        else:
            raise ValueError('Неизвестная команда учёта.')
    except (StudyError, ValueError, KeyError, TypeError) as exc:
        result = {'error': str(exc)}
    print(_json(result))

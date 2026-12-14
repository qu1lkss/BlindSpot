"""Контракты ролей и обмен заданиями с диспетчером AI Studio."""

from contextlib import closing, contextmanager
import json
from pathlib import Path
import sqlite3
import sys
import time
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import Field
from .input_schema import Schema, Text
from .knowledge import _json


class Proposal(Schema):
    method: Text
    kind: Literal['segment', 'noise', 'missing']
    feature: Text
    rule: dict
    parameters: dict[str, str | float | int | bool]
    sources: Annotated[list[Text], Field(min_length=1, max_length=16)]
    reason: Text
    label_condition: str
    parent: str | None
    critic_message: str | None


class Critique(Schema):
    decision: Literal['accept', 'refine', 'reject']
    sources: Annotated[list[Text], Field(min_length=1, max_length=16)]
    reason: Text
    feedback: Text


class ResultReview(Schema):
    decision: Literal['refine', 'stop']
    feedback: Text


SCHEMAS = {'researcher': Proposal, 'critic': Critique, 'result_critic': ResultReview}

PROMPTS = {
    'result_critic': 'Review the measured F1 comparison and tested conditions. Decide whether another permissible test '
        'on this feature is worth testing. Use effect, sample sizes and accuracies. Choose refine or stop '
        'and explain your decision using the measurements in one Russian sentence. Return JSON.',
    'researcher': 'You are the Researcher. Propose one test from the selected method and feature. '
        'Copy an allowed operator and an exact candidate value, preserving all digits. In sources, include '
        'both the passport fragment ID for the selected feature and the method fragment ID for the selected method. '
        'A segment selects existing rows, including on immutable features. For segment parameters={}, label_condition="". '
        'For transformations rule={}; use only an explicitly permitted mutation and its label condition. '
        'For the first proposal parent and critic_message are null. When a previous proposal is supplied, address the feedback. When a previous experiment is supplied, cite it, '
        'and use the previous F1 result and Critic feedback to explain the changed threshold or category. '
        'Return JSON only. Keep the Russian reason to one sentence. Source IDs must match the context.',
    'critic': 'You are the search Critic. Review the proposal against supplied rules and F1 measurements. '
        'Recommend accept, refine or reject based on whether the proposed test is feasible. A segment selects '
        'existing rows; immutable features can be used in its conditions. For transformations check explicit '
        'mutation permission and label preservation. Check the method limits and available evidence. '
        'The experiment will measure group sizes and effect; do not assume an outcome. '
        'Return JSON only with concise Russian reason and feedback. '
        'Source IDs must match the context. Your recommendation is not execution permission.',
}


class Ledger:
    """Журнал оркестратора A22; попытка расходуется до обращения к модели."""
    def __init__(self, work, study, policy, deadline):
        self.path = Path(work) / 'search.sqlite3'
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.policy = policy
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id=1), study TEXT, policy TEXT, deadline REAL);
                CREATE TABLE IF NOT EXISTS call (id TEXT PRIMARY KEY, record TEXT NOT NULL);
            ''')
            db.execute('INSERT OR IGNORE INTO run VALUES (1,?,?,?)', (study, _json(policy.model_dump()), deadline))
            stored = db.execute('SELECT study,policy,deadline FROM run').fetchone()
            if tuple(stored[:2]) != (study, _json(policy.model_dump())):
                raise ValueError('Журнал принадлежит другой версии или регламенту.')
            self.deadline = min(stored[2], deadline)
            db.execute('UPDATE run SET deadline=?', (self.deadline,))

    def connect(self):
        return closing_transaction(self.path)

    def used(self):
        with self.connect() as db:
            return db.execute('SELECT COUNT(*) FROM call').fetchone()[0]

    def events(self):
        with self.connect() as db:
            return [json.loads(r[0]) for r in db.execute('SELECT record FROM call ORDER BY rowid')]

    def reserve(self, record):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if time.time() >= self.deadline or db.execute('SELECT COUNT(*) FROM call').fetchone()[0] >= self.policy.max_calls:
                raise ValueError('Исчерпан лимит обращений или времени поиска.')
            record.update(id=str(uuid4()), started=time.time(), status='interrupted')
            db.execute('INSERT INTO call VALUES (?,?)', (record['id'], _json(record)))

    def finish(self, record):
        record['elapsed'] = time.time() - record['started']
        with self.connect() as db:
            db.execute('UPDATE call SET record=? WHERE id=?', (_json(record), record['id']))


@contextmanager
def closing_transaction(path):
    with closing(sqlite3.connect(path, timeout=5)) as db, db:
        yield db


def validate_response(role, raw, context):
    result = SCHEMAS[role].model_validate_json(raw).model_dump()
    known = {f['id'] for f in context['fragments']}
    if not set(result.get('sources', [])) <= known:
        raise ValueError('Ответ ссылается на неизвестный источник.')
    return result


def runtime_schema(value):
    # Декодеру передаём базовую схему; полный контракт проверяем после ответа.
    if isinstance(value, dict):
        return {key: runtime_schema(item) for key, item in value.items() if key != 'pattern'}
    if isinstance(value, list):
        return [runtime_schema(item) for item in value]
    return value


def generation_schema(role, context, payload):
    schema = runtime_schema(SCHEMAS[role].model_json_schema())
    props = schema['properties']
    sources = [f['id'] for f in context['fragments']]
    if sources and 'sources' in props:
        props['sources']['items'] = {'type': 'string', 'enum': sources}
    if role == 'researcher' and context.get('method') and context.get('feature'):
        method = next(json.loads(f['text']) for f in context['fragments'] if f['id'] == 'method:' + context['method'])
        props['method'] = {'const': context['method']}
        props['feature'] = {'const': context['feature']}
        props['kind'] = {'const': method['kind']}
        props['parent'] = {'const': payload.get('parent')}
        props['critic_message'] = {'const': payload.get('critic_message')}
        if method['kind'] == 'segment':
            props['parameters'] = {'type': 'object', 'properties': {}, 'additionalProperties': False}
            props['label_condition'] = {'const': ''}
            candidates = payload.get('candidates', [])
            props['rule'] = {'type': 'object', 'properties': {
                'op': {'enum': payload.get('operators', ['le', 'ge', 'eq'])},
                'feature': {'const': context['feature']}, 'value': {'enum': candidates}},
                'required': ['op', 'feature', 'value'], 'additionalProperties': False}
        else:
            props['rule'] = {'type': 'object', 'properties': {}, 'additionalProperties': False}
            props['parameters'] = {'type': 'object', 'properties': {
                key: {'type': 'number', 'minimum': method['ranges'][key][0], 'maximum': method['ranges'][key][1]}
                if key in method['ranges'] else {'const': value} for key, value in method['parameters'].items()},
                'required': list(method['parameters']), 'additionalProperties': False}
    return schema


def validate_bindings(value, schema):
    """Проверяем ограничения конкретного запроса поверх общей Pydantic-схемы."""
    def equal(left, right):
        return left == right and isinstance(left, bool) == isinstance(right, bool)

    if 'const' in schema and not equal(value, schema['const']):
        raise ValueError('Ответ изменил зафиксированное поле запроса.')
    if 'enum' in schema and not any(equal(value, option) for option in schema['enum']):
        raise ValueError('Ответ выбрал значение вне разрешённых кандидатов.')
    if 'minimum' in schema and value < schema['minimum'] or 'maximum' in schema and value > schema['maximum']:
        raise ValueError('Параметр вышел за пределы запроса.')
    if isinstance(value, dict):
        props=schema.get('properties', {})
        if schema.get('additionalProperties') is False and set(value)-set(props):
            raise ValueError('Ответ содержит лишние поля.')
        if set(schema.get('required', []))-set(value):
            raise ValueError('В ответе отсутствует обязательное поле.')
        for key, item in value.items():
            validate_bindings(item, props.get(key, {}))
    elif isinstance(value, list):
        for item in value:
            validate_bindings(item, schema.get('items', {}))


def build_request(role, context, payload):
    output_schema = generation_schema(role, context, payload)
    refinement = role == 'researcher' and 'previous_rule' in payload
    if refinement:
        output_schema = {'type': 'object', 'properties': {
            'value': {'enum': payload['candidates']}, 'reason': {'type': 'string', 'minLength': 1}},
            'required': ['value', 'reason'], 'additionalProperties': False}
    system = ('Copy a new value exactly from the candidates, preserving all digits. Choose it using '
              'the previous F1 result and the Critic feedback. '
              'Return JSON with value and one short Russian sentence explaining the choice.'
              if refinement else PROMPTS[role])
    if role == 'researcher' and payload.get('previous_proposal'):
        system += ' Revise the previous proposal using the supplied feedback and preserve its parent and critic_message links.'
    return {'system': system, 'context': context, 'task': payload}, output_schema


def parse_reply(role, raw, context, payload, output_schema):
    if role == 'researcher' and 'previous_rule' in payload:
        reply = json.loads(raw)
        if not isinstance(reply, dict):
            raise ValueError('Ответ уточнения должен быть объектом.')
        validate_bindings(reply, output_schema)
        proposal = {
            'method': context['method'], 'feature': context['feature'], 'kind': 'segment',
            'rule': {**payload['previous_rule'], 'value': reply['value']}, 'parameters': {},
            'sources': ['passport:' + context['feature'], 'method:' + context['method'], payload['required_source']],
            'reason': reply['reason'], 'label_condition': '', 'parent': payload['parent'],
            'critic_message': payload['critic_message'],
        }
        result = validate_response(role, _json(proposal), context)
    else:
        result = validate_response(role, raw, context)
        validate_bindings(result, output_schema)
        if role == 'researcher' and payload.get('required_source') and payload['required_source'] not in result['sources']:
            raise ValueError('Уточнение должно ссылаться на предыдущий опыт.')
    return result


def ask(role, context, payload, policy, ledger, generate):
    prompt, output_schema = build_request(role, context, payload)
    for attempt in range(policy.retries + 1):
        record = {'role': role, 'attempt': attempt, 'prompt': prompt, 'policy': policy.model_dump(),
                  'schema': output_schema}
        ledger.reserve(record)
        try:
            deadline = min(ledger.deadline, time.time() + policy.call_seconds)
            if isinstance(generate, DispatcherModel):
                raw = generate.request(record['id'], role, context, payload, deadline)
            else:
                raw = generate(prompt, output_schema, deadline)
            record['raw'] = raw
            if time.time() >= deadline:
                raise TimeoutError('Истёк срок обращения к модели.')
            result = parse_reply(role, raw, context, payload, output_schema)
            record.update(status='ok', response=result)
        except (ValueError, OSError, TimeoutError, KeyError, TypeError) as exc:
            record.update(status='error', reason=f'{type(exc).__name__}: {str(exc)[:1500]}')
            ledger.finish(record)
            if attempt == policy.retries:
                raise ValueError(record['reason']) from exc
        else:
            ledger.finish(record)
            return result


class DispatcherModel:
    """Внешний процесс получает только роль, ссылки и срок задания."""

    def request(self, call_id, role, context, payload, deadline):
        if time.time() >= deadline:
            raise TimeoutError('Истёк срок обращения к модели.')
        print(_json({'type': 'model_request', 'id': call_id, 'role': role, 'deadline': deadline,
                     'sources': [f['id'] for f in context['fragments']],
                     'critic_message': payload.get('critic_message')}), flush=True)
        line = sys.stdin.readline(1024 * 1024)
        if not line:
            raise ValueError('Диспетчер не ответил.')
        response = json.loads(line)
        if response.get('error'):
            raise ValueError(response['error'])
        if not isinstance(response.get('raw'), str):
            raise ValueError('Неверный ответ диспетчера.')
        return response['raw']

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
from .input_schema import Schema, Text, _json_pairs, _json_constant
from .knowledge import _json
from .segment_reviews import ADAPTIVE, GUIDED, limited_change, review_options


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
    def __init__(self, work, study, policy, deadline, *, scheduled=False):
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
            # При продолжении контроллер уже вычел активное время прошлых заданий.
            # Вне очереди нельзя продлить срок повторным открытием журнала.
            self.deadline = deadline if scheduled else min(stored[2], deadline)
            db.execute('UPDATE run SET deadline=?', (self.deadline,))

    def connect(self):
        return closing_transaction(self.path)

    def used(self):
        with self.connect() as db:
            return self._count(db)

    @staticmethod
    def _count(db):
        return db.execute("SELECT COUNT(*) FROM call WHERE json_extract(record,'$.local') IS NOT 1").fetchone()[0]

    def events(self):
        with self.connect() as db:
            return [json.loads(r[0]) for r in db.execute('SELECT record FROM call ORDER BY rowid')]

    def reserve(self, record):
        with self.connect() as db:
            db.execute('BEGIN IMMEDIATE')
            if time.time() >= self.deadline or (not record.get('local') and self._count(db) >= self.policy.max_calls):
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


class ReplyConstraintError(ValueError):
    """Безопасное описание ограничения без текста ответа модели."""


def _reply_json(raw):
    # Запрещаем неоднозначные ответы с повторным ключом, включая вложенные поля.
    try:
        return json.loads(raw, object_pairs_hook=_json_pairs, parse_constant=_json_constant)
    except RecursionError:
        raise ReplyConstraintError('Слишком много вложенных уровней JSON.') from None


def validate_response(role, raw, context):
    result = SCHEMAS[role].model_validate(_reply_json(raw)).model_dump()
    known = {f['id'] for f in context['fragments']}
    if not set(result.get('sources', [])) <= known:
        raise ReplyConstraintError('Ответ ссылается на неизвестный источник.')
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
        raise ReplyConstraintError('Ответ изменил зафиксированное поле запроса.')
    if 'enum' in schema and not any(equal(value, option) for option in schema['enum']):
        raise ReplyConstraintError('Ответ выбрал значение вне разрешённых кандидатов.')
    if 'minimum' in schema and value < schema['minimum'] or 'maximum' in schema and value > schema['maximum']:
        raise ReplyConstraintError('Параметр вышел за пределы запроса.')
    if isinstance(value, dict):
        props=schema.get('properties', {})
        if schema.get('additionalProperties') is False and set(value)-set(props):
            raise ReplyConstraintError('Ответ содержит лишние поля.')
        if set(schema.get('required', []))-set(value):
            raise ReplyConstraintError('В ответе отсутствует обязательное поле.')
        for key, item in value.items():
            validate_bindings(item, props.get(key, {}))
    elif isinstance(value, list):
        for item in value:
            validate_bindings(item, schema.get('items', {}))


def build_request(role, context, payload):
    actions = review_options(role, payload)
    if actions:
        schema = {'type':'object','properties':{'action':{'type':'string','enum':list(actions)}},
                  'required':['action'],'additionalProperties':False}
        if role == 'critic':
            system = ('Оцени добавочную пользу гипотезы на F1. Пороги и размер уже проверены. '
                      'near_duplicate означает почти ту же группу, weak_parent — подгруппу без '
                      'снижения точности у родительской группы, coverage_tradeoff — упущенный охват. '
                      'Сопоставь обоснование с nearest, added, removed и другими вариантами. Выбери '
                      'главный риск. Если нет отдельного механизма ошибок, отклони повтор (reject) '
                      'или запроси другую границу (refine), когда она может устранить риск. '
                      'Допускай проверку (accept) только при содержательном отличии гипотезы.')
        else:
            system = ('Оцени измеренный эффект на F1 относительно порога, размеры обеих групп и '
                      'новизну альтернатив. Выбери stop, если нет причины ждать более полезного '
                      'результата. Иначе рекомендуй одно конкретное изменение границы или категории '
                      'из alternatives. Код refine_1 соответствует первому варианту и так далее. '
                      'Результаты F1 не доказывают подтверждение гипотезы.')
        system += ' Скопируй один допустимый код из схемы в поле action. Верни только JSON.'
        return {'system':system,'context':context,'task':payload},schema
    if role == 'researcher' and 'operands' in payload:
        choices = payload['choices']
        props = {'pair': {'type':'string','enum':[c['pair'] for c in choices]}}
        props['reason'] = {'type':'string','minLength':1}
        schema = {'type':'object','properties':props,'required':list(props),'additionalProperties':False}
        # Достаточно номеров операндов и поддержки. Полное правило восстанавливается локально.
        task = {**payload,'choices':[{k:v for k,v in c.items() if k not in ('rule','evidence','choice','left','right')}
                                    for c in choices]}
        system = ('Предложи гипотезу об ошибках на пересечении двух признаков. В operands даны признаки '
                  'и возможные границы. В каждой строке choices поле pair объединяет номера двух условий '
                  'через плюс. Выбери признаки и границы, скопируй целиком одну допустимую строку pair из choices. '
                  'Не складывай номера. Измерены только original_terms по отдельности. nearest показывает '
                  'сходство с прежней группой, outside_previous — число новых строк. Объясни, почему сочетание '
                  'обоих условий может выявить особую причину ошибок. Не выдумывай точность. Верни JSON '
                  'с полями pair и reason. Обоснование напиши одним предложением по-русски.')
        if payload.get('strategy') == GUIDED:
            system = ('Найди подгруппу, в которой классификатор может ошибаться чаще. '
                      'В operands поле effect_f1 показывает падение точности для точного одиночного '
                      'условия. У других границ такого измерения нет. Эффект сочетания неизвестен. '
                      'Предпочитай сочетания с поддержкой обоих условий. Меняй границу или категорию, '
                      'если смысл признаков даёт конкретную причину ожидать больше ошибок. '
                      'Ноль в outside_previous допустим для локализации ошибки внутри известной группы. '
                      'Из choices скопируй один код pair целиком, без сложения номеров. '
                      'Верни только JSON с полями pair и reason. В reason одним предложением по-русски '
                      'объясни связь признаков. Не выдумывай измерений.')
        return {'system':system,'context':context,'task':task},schema
    if role == 'researcher' and 'choices' in payload:
        schema = {'type': 'object', 'properties': {
            'choice': {'type': 'integer', 'enum': [c['choice'] for c in payload['choices']]},
            'reason': {'type': 'string', 'minLength': 1}},
            'required': ['choice', 'reason'], 'additionalProperties': False}
        goal = ('Compare the observed F1 errors in the two original groups and their overlap sizes. '
                'Prefer an intersection that could isolate a distinct failure pattern. '
                if payload.get('links') else
                'Consider both tails and uncommon supported categories. Use the feature meaning to identify '
                'a plausible source of classification errors, rather than simply choosing the largest group. ')
        if payload.get('error_direction'):
            goal = ('The listed groups are overrepresented among baseline F1 errors. '
                    'Different tails or individual values can both matter. Select a well-supported group '
                    'and explain why the feature could matter. The clue does not establish the size of the drop. ')
        if payload.get('parent'):
            goal = ('Use the previous rule, the Critic feedback and F1 evidence to choose a revision. '
                    'Keep the comparison direction and choose a different threshold or category. '
                    + (goal if payload.get('error_direction') else ''))
        if any('outside_previous' in choice for choice in payload['choices']):
            goal += ('outside_previous counts rows outside previously measured high-drop groups on F1. '
                     'The error direction may refer to these remaining rows. Prefer a distinct failure '
                     'pattern with meaningful new coverage. A nested group can localize a severe failure. '
                     'The outside count measures rows, not errors. ')
        system = ('You are the Researcher. Select one of the supplied segment choices. ' + goal +
                  'The new segment has not been measured yet. Do not invent its accuracy. '
                  'Return JSON with the integer choice ID and a one-sentence Russian reason. '
                  'Describe the hypothesis without repeating the choice number or claiming a result.')
        return {'system': system, 'context': context, 'task': payload}, schema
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
    if role == 'critic' and 'f1_thresholds' in payload:
        system = (
            'You are the search Critic. Assess whether this segment is a feasible, distinct F1 test. '
            'The controller verified each term against F1. In f1_thresholds, matches identifies the exact '
            'quartiles (p25, p50 median, p75), including ties. observed_category is a value present on F1. '
            'These facts satisfy the threshold or category requirement. The researcher need not restate them. '
            'support gives the actual sizes of the group and its complement, including for intersections. '
            'Filtering immutable features is allowed. No values are changed. '
            'An error direction or a possible failure pattern is a hypothesis. The effect is still unknown. '
            'Accept a feasible test. Request refinement only for a specific fixable issue, or reject for a '
            'concrete conflict with the method or prior tests. Cite exact context IDs. '
            'Return JSON only with concise Russian reason and feedback.')
        if 'outside_previous' in payload:
            system += (' outside_previous counts rows outside earlier high-drop groups. Prefer new coverage '
                       'in feedback. Zero alone is not grounds to reject a distinct intersection or refinement.')
    return {'system': system, 'context': context, 'task': payload}, output_schema


def parse_reply(role, raw, context, payload, output_schema):
    actions = review_options(role, payload)
    if actions:
        reply = _reply_json(raw)
        if not isinstance(reply,dict) or not isinstance(reply.get('action'),str):
            raise ReplyConstraintError('Критику нужно выбрать действие из задания.')
        validate_bindings(reply,output_schema)
        if reply['action'] not in actions:
            raise ReplyConstraintError('Действие недоступно для этого опыта.')
        review = actions[reply['action']]
        if role == 'critic':
            review['sources'] = payload['proposal']['sources']
        validated = validate_response(role,_json(review),context)
        if role == 'result_critic' and payload['strategy'] == GUIDED and review['decision'] == 'refine':
            # Код уже проверен по закрытому перечню. Сохраняем номер отдельно от текста.
            validated['refine_choice'] = int(reply['action'].removeprefix('refine_'))
        return validated
    if role == 'researcher' and 'choices' in payload:
        reply = _reply_json(raw)
        key, expected = ('pair',str) if 'operands' in payload else ('choice',int)
        if not isinstance(reply, dict) or type(reply.get(key)) is not expected:
            raise ReplyConstraintError('Для пересечения нужна допустимая пара.' if key=='pair'
                                       else 'Для выбора сегмента нужен целый номер.')
        if not isinstance(reply.get('reason'),str):
            raise ReplyConstraintError('Нужно обоснование выбора.')
        validate_bindings(reply, output_schema)
        option = next((c for c in payload['choices'] if c.get(key)==reply[key]),None)
        if option is None:
            raise ReplyConstraintError('Сочетание условий не прошло проверку поддержки на F1.')
        rule = option['rule']
        terms = rule['args'] if rule['op'] == 'and' else [rule]
        sources = ['method:' + context['method'], *('passport:' + term['feature'] for term in terms),
                   *option.get('evidence', ())]
        if payload.get('required_source'):
            sources.append(payload['required_source'])
        proposal = dict(method=context['method'], feature=context['feature'], kind='segment', rule=rule,
                        sources=sources, reason=reply['reason'], parameters={}, label_condition='',
                        parent=payload.get('parent'), critic_message=payload.get('critic_message'))
        return validate_response(role, _json(proposal), context)
    if role == 'researcher' and 'previous_rule' in payload:
        reply = _reply_json(raw)
        if not isinstance(reply, dict):
            raise ReplyConstraintError('Ответ уточнения должен быть объектом.')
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
            raise ReplyConstraintError('Уточнение должно ссылаться на предыдущий опыт.')
    return result


def local_reply(role, payload):
    """Решение без генерации. Диспетчер вычисляет его по своему доверенному заданию."""
    if payload.get('strategy') not in ADAPTIVE:
        return None
    if role == 'researcher' and payload.get('strategy') == GUIDED and 'refine_choice' in payload:
        index = payload['refine_choice']
        if (not payload.get('parent') or not payload.get('critic_message') or not payload.get('required_source')
                or type(index) is not int or not 1 <= index <= len(payload['choices'])):
            raise ValueError('Уточнение не соответствует отзыву Критика.')
        return dict(choice=payload['choices'][index-1]['choice'], reason='Проверить уточнение, выбранное Критиком по результатам F1.')
    if role == 'researcher' and len(payload['choices']) == 1:
        option = payload['choices'][0]
        key = 'pair' if 'operands' in payload else 'choice'
        if payload.get('direct_pair'):
            return {key:option[key], 'reason':'Проверить пересечение двух условий с падением точности выше порога на F1.'}
        return {key:option[key], 'reason':'Единственная доступная группа на F1.'}
    if role != 'critic':
        return None
    proposal = payload['proposal']
    nearest = payload.get('nearest')
    decision = 'accept'
    feedback = 'Проверить гипотезу на F1.'
    reason = 'Группа и дополнение достаточны, повторов на F1 нет.'
    if min(payload['support'].values()) < payload['minimum_per_group']:
        decision, reason, feedback = 'reject','Недостаточно строк на F1.','Расширить выборку.'
    elif limited_change(nearest, payload['min_group'], payload['minimum_per_group']):
        can_refine = (payload['alternatives'] and not proposal.get('parent') and proposal['rule']['op']!='and')
        decision = 'refine' if can_refine else 'reject'
        reason = (f"Группа почти повторяет проверенную. Изменилось {nearest['changed_rows']} строк F1 "
                  f"(добавлено {nearest['added']}, исключено {nearest['removed']}).")
        feedback = 'Выбрать другую границу или категорию с большим отличием от прошлых групп.'
    elif payload['risks']:
        return None
    return dict(decision=decision, reason=reason, feedback=feedback, sources=proposal['sources'])


def ask(role, context, payload, policy, ledger, generate):
    prompt, output_schema = build_request(role, context, payload)
    # Облачный вызов мог быть оплачен даже при тайм-ауте. Следующий шаг
    # выбирает диспетчер после проверки журнала и остатка бюджета.
    retries = 0 if isinstance(generate, DispatcherModel) else policy.retries
    for attempt in range(retries + 1):
        record = {'role': role, 'attempt': attempt, 'prompt': prompt, 'policy': policy.model_dump(),
                  'schema': output_schema}
        if isinstance(generate, DispatcherModel) and local_reply(role, payload) is not None:
            record['local'] = True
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
            if attempt == retries:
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

"""Программный допуск: рекомендация Критика не заменяет проверки."""
import hashlib
import json
import math
from pathlib import Path
import time
from uuid import uuid4

from .knowledge import _json
from .language import closing_transaction, validate_response


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    require(type(value) in (int, float) and math.isfinite(value), 'Нужно конечное число.')
    return float(value)


def canonical_rule(rule, columns, sources, depth=0):
    require(isinstance(rule, dict), 'Правило должно быть JSON-объектом.')
    op = rule.get('op')
    if op == 'and':
        require(depth == 0 and set(rule) == {'op','args'} and isinstance(rule['args'], list)
                and len(rule['args']) == 2, 'Разрешено пересечение ровно двух простых условий.')
        args = [canonical_rule(arg, columns, sources, depth+1) for arg in rule['args']]
        return {'op': op, 'args': sorted(args, key=_json)}
    require(set(rule) == {'op','feature','value'} and op in ('eq','le','ge','in'), 'Неизвестная операция правила.')
    feature = rule['feature']
    require(isinstance(feature, str) and feature in columns, 'Неизвестный признак в правиле.')
    column = columns[feature]
    require(column['role'] == 'feature' and 'passport:' + feature in sources,
            'Для каждого признака правила нужен источник паспорта.')
    value = rule['value']
    if column['type'] in ('number','integer') and column.get('categories') is None:
        require(op in ('eq','le','ge'), 'Числовое правило использует сравнение.')
        value = number(value)
        require(column['min'] <= value <= column['max'], 'Порог выходит за границы паспорта.')
    else:
        require(op in ('eq','in'), 'Категории поддерживают равенство или принадлежность.')
        values = value if op == 'in' else [value]
        require(isinstance(values, list) and 0 < len(values) <= 100, 'Нужен непустой список категорий.')
        allowed = column.get('categories') or ([False, True] if column['type'] == 'boolean' else [])
        require(all(any(type(v) is type(a) and v == a for a in allowed) for v in values), 'Неизвестная категория.')
        value = sorted({_json(v): v for v in values}.values(), key=_json) if op == 'in' else value
        if op == 'in' and len(value) == 1:
            op, value = 'eq', value[0]
    return {'op': op, 'feature': feature, 'value': value}


def check(proposal, critique, context, passport, catalog):
    proposal = validate_response('researcher', _json(proposal), context)
    critique = validate_response('critic', _json(critique), context)
    require(critique['decision'] == 'accept', 'Критик просит уточнение или отклонил предложение.')
    columns = {c['name']: c for c in passport['columns']}
    methods = {m['id']: m for m in catalog['methods']}
    require(proposal['method'] in methods, 'Неизвестная методика.')
    method = methods[proposal['method']]
    require(method['kind'] == proposal['kind'], 'Вид опыта не совпадает с методикой.')
    feature = proposal['feature']
    require(feature in columns and columns[feature]['role'] == 'feature', 'Нужно выбрать признак модели.')
    require({'passport:' + feature, 'method:' + method['id']} <= set(proposal['sources']),
            'Нет обязательных ссылок на паспорт и методику.')
    require((proposal['parent'] is None) == (proposal['critic_message'] is None), 'Уточнение должно ссылаться на гипотезу и замечание.')
    parameters = proposal['parameters']
    require(parameters.keys() == method['parameters'].keys(), 'Набор параметров не совпадает с каталогом.')
    for key, value in parameters.items():
        if key in method['ranges']:
            value = number(value)
            require(method['ranges'][key][0] <= value <= method['ranges'][key][1], 'Параметр выходит за пределы методики.')
        else:
            require(type(value) is type(method['parameters'][key]) and value == method['parameters'][key],
                    'Нельзя менять фиксированный параметр методики.')
    column = columns[feature]
    kind = proposal['kind']
    if kind == 'segment':
        require(not parameters and not proposal['label_condition'], 'Сегмент только отбирает строки.')
        rule = canonical_rule(proposal['rule'], columns, proposal['sources'])
        rule_features = {a['feature'] for a in rule['args']} if rule['op'] == 'and' else {rule['feature']}
        require(feature in rule_features, 'Выбранный признак отсутствует в правиле.')
        parameters = {}
    else:
        require(not proposal['rule'], 'Воздействие не должно содержать правило сегмента.')
        require(column.get('mutable') is True, 'Паспорт не разрешает изменение признака.')
        require(column.get('label_condition') and proposal['label_condition'] == column['label_condition'],
                'Не соблюдено условие сохранения правильного класса.')
        limits = column.get('mutation') or {}
        if kind == 'noise':
            require(column['type'] == 'number' and column.get('categories') is None,
                    'Шум поддержан для непрерывного числового признака.')
            require(set(parameters) == {'amplitude'}, 'Для шума нужен только amplitude.')
            value = number(parameters['amplitude'])
            require(limits.get('noise_abs_max') is not None and 0 < value <= limits['noise_abs_max'],
                    'Нет разрешённого предела шума, сохраняющего класс.')
            parameters = {'amplitude': value}
        else:
            require(column.get('nullable') is True, 'Паспорт запрещает пропуски.')
            require(set(parameters) == {'fraction'}, 'Для пропусков нужен только fraction.')
            value = number(parameters['fraction'])
            require(limits.get('missing_probability_max') is not None and 0 < value <= limits['missing_probability_max'] <= 1,
                    'Нет разрешённой вероятности пропуска, сохраняющей класс.')
            parameters = {'fraction': value}
        rule = {}
    result = {**proposal, 'rule': rule, 'parameters': parameters}
    # ID методики не меняет смысл одного и того же воздействия.
    identity = {'kind': kind, 'rule': rule, 'feature': feature if kind != 'segment' else None, 'parameters': parameters}
    return result, hashlib.sha256(_json(identity).encode()).hexdigest()


def execute(work, proposal, critique, context, passport, catalog, *, deadline, max_experiments,
            baseline_used, seed, experimenter, call_ids=(), critic_call_id=None):
    path = Path(work) / 'search.sqlite3'
    decision_id = str(uuid4())
    record = {'decision_id': decision_id, 'created': time.time(), 'proposal': proposal, 'critique': critique,
              'context': context, 'call_ids': list(call_ids), 'critic_call_id': critic_call_id, 'status': 'rejected', 'experiment_id': None}
    with closing_transaction(path) as db:
        db.executescript('''
            CREATE TABLE IF NOT EXISTS admission (id TEXT PRIMARY KEY, record TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS search_experiment (
                id TEXT PRIMARY KEY, signature TEXT UNIQUE NOT NULL, decision_id TEXT NOT NULL,
                parameters TEXT NOT NULL, status TEXT NOT NULL, result TEXT);
        ''')
        db.execute('BEGIN IMMEDIATE')
        try:
            admitted, signature = check(proposal, critique, context, passport, catalog)
            if admitted['parent'] is not None:
                parent = db.execute('SELECT record FROM admission WHERE id=?', (admitted['parent'],)).fetchone()
                require(parent is not None, 'Не найдена исходная гипотеза.')
                previous = json.loads(parent[0])
                if previous['status'] == 'completed':
                    require(db.execute("SELECT 1 FROM sqlite_master WHERE name='call'").fetchone(),
                            'Не найден журнал Критика.')
                    event = db.execute('SELECT record FROM call WHERE id=?', (admitted['critic_message'],)).fetchone()
                    review = json.loads(event[0]) if event else {}
                    require(review.get('role') == 'result_critic' and review.get('status') == 'ok'
                            and review['prompt']['task']['parent'] == admitted['parent']
                            and review['response']['decision'] == 'refine', 'Не найдено замечание по результату опыта.')
                else:
                    require(previous['status'] == 'rejected' and previous['critique']['decision'] == 'refine'
                            and previous['critic_call_id'] == admitted['critic_message'],
                            'Нет запроса Критика на исправление предложения.')
            require(time.time() < deadline, 'Исчерпан срок поиска.')
            used = db.execute('SELECT COUNT(*) FROM search_experiment').fetchone()[0]
            require(used + baseline_used < max_experiments, 'Исчерпан бюджет опытов.')
            require(not db.execute('SELECT 1 FROM search_experiment WHERE signature=?', (signature,)).fetchone(),
                    'Такой опыт уже запускался.')
            experiment_id = str(uuid4())
            admitted.update(seed=seed, experiment_id=experiment_id, deadline=deadline)
            record.update(status='admitted', experiment_id=experiment_id, parameters=admitted,
                          experiments_used=used + baseline_used + 1)
            db.execute('INSERT INTO search_experiment VALUES (?,?,?,?,?,NULL)',
                       (experiment_id, signature, decision_id, _json(admitted), 'interrupted'))
        except (ValueError, KeyError, TypeError) as exc:
            record['reason'] = str(exc)
        record['elapsed'] = time.time()-record['created']
        db.execute('INSERT INTO admission VALUES (?,?)', (decision_id, _json(record)))
    if record['status'] == 'rejected':
        return record
    try:
        # Резерв опыта уже записан: сбой и повтор не обнулят расход.
        result = experimenter(admitted)
        require(time.time() < deadline, 'Опыт превысил срок поиска.')
        record.update(status='completed', result=result)
    except Exception as exc:
        record.update(status='error', reason=f'{type(exc).__name__}: {exc}')
    record['elapsed'] = time.time()-record['created']
    with closing_transaction(path) as db:
        db.execute('UPDATE search_experiment SET status=?,result=? WHERE id=?',
                   (record['status'], _json(record.get('result')), experiment_id))
        db.execute('UPDATE admission SET record=? WHERE id=?', (_json(record), decision_id))
    return record

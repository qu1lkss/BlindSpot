"""Исполнение зафиксированного опыта F1 без обращения к языковой модели."""
import json
import time

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .adapters.base import open_model, predict
from .statistics import metric_rows
from .storage import digest


def matches(rule, row):
    op = rule['op']
    if op == 'and':
        return all(matches(arg, row) for arg in rule['args'])
    if op not in ('eq','le','ge','in'):
        raise ValueError('Неизвестная операция правила.')
    value = row[rule['feature']]
    if value is None:
        return False
    expected = rule['value']
    if op == 'eq':
        return value == expected
    if op == 'le':
        return value <= expected
    if op == 'ge':
        return value >= expected
    return value in expected


def transform(rows, column, spec):
    rng = np.random.default_rng(spec['seed'])
    name = spec['feature']
    result = [dict(row) for row in rows]
    if spec['kind'] == 'missing':
        for row, remove in zip(result, rng.random(len(rows)) < spec['parameters']['fraction']):
            if remove:
                row[name] = None
    elif spec['kind'] == 'noise':
        amplitude = spec['parameters']['amplitude']
        for row, delta in zip(result, rng.uniform(-amplitude, amplitude, len(rows))):
            if row[name] is None:
                continue
            original = row[name]
            value = min(column['max'], max(column['min'], original + float(delta)))
            if column.get('precision') is not None:
                value = round(value, column['precision'])
            if abs(value-original) <= amplitude and column['min'] <= value <= column['max']:
                row[name] = value
    else:
        raise ValueError('Неизвестный вид воздействия.')
    return result


def compute_experiment(folder, work, spec, *, data_path=None):
    passport = json.loads((folder / 'passport.json').read_text())
    roles = {c['role']: c['name'] for c in passport['columns']}
    data = pq.read_table(data_path if data_path is not None else folder / 'f1.parquet')
    rows = data.to_pylist()
    if time.time() >= spec['deadline']:
        raise TimeoutError('Истёк срок опыта.')
    session = open_model(folder / 'model.onnx', passport)
    def labels(values):
        result = []
        for start in range(0, len(values), 1024):
            if time.time() >= spec['deadline']:
                raise TimeoutError('Истёк срок опыта.')
            result.extend(predict(session, passport, values[start:start+1024]))
        return result
    base = labels(rows)
    truth = data[roles['target']].to_pylist()
    if spec['kind'] == 'segment':
        selected = [matches(spec['rule'], row) for row in rows]
        after = base
        left = [i for i, yes in enumerate(selected) if yes]
        right = [i for i, yes in enumerate(selected) if not yes]
    else:
        column = next(c for c in passport['columns'] if c['name'] == spec['feature'])
        after = labels(transform(rows, column, spec))
        selected = [True] * len(rows)
        left = right = list(range(len(rows)))
    def accuracy(indices, predictions):
        return sum(truth[i] == predictions[i] for i in indices)/len(indices) if indices else None
    before_accuracy = accuracy(right, base)
    after_accuracy = accuracy(left, after)
    effect = before_accuracy-after_accuracy if before_accuracy is not None and after_accuracy is not None else None
    output = work / (spec['experiment_id'] + '.parquet')
    temporary = output.with_suffix('.tmp')
    target_type = data[roles['target']].type
    table = pa.table({'row_id': data[roles['id']], 'truth': data[roles['target']],
                      'baseline': pa.array(base, type=target_type), 'prediction': pa.array(after, type=target_type),
                      'selected': selected})
    pq.write_table(table, temporary)
    temporary.replace(output)
    paired = {}
    if data_path is not None and spec['kind'] in ('noise', 'missing'):
        paired = {'lost': sum(t == x and t != y for t,x,y in zip(truth,base,after)),
                  'gained': sum(t != x and t == y for t,x,y in zip(truth,base,after))}
    return {**paired, 'rows': len(rows), 'selected': len(left), 'reference': len(right), 'effect': effect,
            'reference_accuracy': before_accuracy,
            'reason': 'Пустая сравниваемая группа.' if effect is None else None,
            'measurements': metric_rows([truth[i] for i in left], [after[i] for i in left], passport['classes']) if left else
                [{'metric': name, 'value': None, 'reason': 'Пустой сегмент.', 'actual': '', 'predicted': ''}
                 for name in ('accuracy', 'macro_f1')],
            'file': output.name, 'sha256': digest(output)}

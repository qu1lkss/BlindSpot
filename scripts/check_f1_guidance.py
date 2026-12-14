"""Проверка планировщика на внутренних разбиениях F1 из O3. Не открывает исходную F2."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from blindspot.adapters.base import open_model, predict
from blindspot.candidates import ranked
from blindspot.confirmation import decision
from blindspot.datasets import split_rows
from blindspot.segment_search import _mask, next_segment, pair_choices, planning_minimum, single_choices

SLOTS = 25
LIMITS = (5, 10, 20)
PLAN = dict(min_group=50, alpha=.05, threshold=.05, mode='exploratory')


def read_f1(path):
    with ZipFile(path) as archive:
        entries = json.loads(archive.read('manifest.json'))['files']

        def read(name):
            member = 'prepared/search/' + name
            data = archive.read(member)
            if sha256(data).hexdigest() != entries[member]:
                raise ValueError('Неверная контрольная сумма ' + name)
            return data

        table = pq.read_table(BytesIO(read('f1.parquet')))
        passport = json.loads(read('passport.json'))
        with TemporaryDirectory() as temp:
            model = Path(temp) / 'model.onnx'
            model.write_bytes(read('model.onnx'))
            session = open_model(model, passport)
    if passport['dependence'] != 'independent':
        raise ValueError('Нужен пример с независимыми наблюдениями.')
    target = next(c['name'] for c in passport['columns'] if c['role'] == 'target')
    labels = table[target]
    predictions = pa.array(predict(session, passport, table.to_pylist()), type=labels.type)
    return table, passport, pc.not_equal(labels, predictions), entries['prepared/search/f1.parquet']


def measure(features, errors, rule):
    if rule['op'] == 'and':
        mask = pc.and_(*(_mask(features, term) for term in rule['args']))
    else:
        mask = _mask(features, rule)
    n = pc.sum(mask).as_py()
    k = len(mask) - n
    wrong = pc.sum(pc.and_(mask, errors)).as_py()
    effect = wrong / n - (pc.sum(errors).as_py() - wrong) / k if n and k else None
    return dict(effect=effect, selected=n, reference=k)


def search(features, errors, columns, guided, picker, seed):
    minimum = planning_minimum(50, .6, len(features)) if guided else 50
    rng = random.Random(seed)
    records = []
    for i in range(SLOTS):
        step = next_segment(features, columns, records, set(), minimum, SLOTS,
                            errors=errors if guided else None)
        if not step:
            raise ValueError('Для сравнения нужны 25 допустимых условий.')
        feature = step['feature']
        if step['segment_ids']:
            rules = [records[j]['parameters']['rule'] for j in step['segment_ids']]
            options = pair_choices(features, rules, minimum)
        else:
            options = single_choices(features[feature], columns[feature], minimum)
            if step.get('focus'):
                options = [options[j] for j in step['focus']]
            elif len(options) > 16:
                options = [options[round(j * (len(options)-1) / 15)] for j in range(16)]
        # Одна равномерная величина на раунд, даже если длина меню изменилась.
        choice = options[0] if picker == 'first' else options[int(rng.random() * len(options))]
        rule = choice['rule']
        spec = dict(feature=feature, rule=rule, parameters={}, kind='segment')
        metrics = measure(features, errors, rule)
        assert metrics['selected'] == choice['selected'] and min(metrics['selected'], metrics['reference']) >= minimum
        records.append(dict(experiment_id=i, parameters=spec, proposal=spec, result=metrics, status='completed'))
    return [record['parameters']['rule'] for record in ranked(records, max(LIMITS))]


def benchmark(archive):
    table, passport, errors, checksum = read_f1(archive)
    columns = {c['name']: c for c in passport['columns'] if c['role'] == 'feature'}
    features = table.select(passport['features'])
    rows = []
    for seed in range(20):
        learn, check = split_rows(table, passport, seed)
        assert not set(learn).intersection(check)
        training, train_errors = features.take(learn), errors.take(learn)
        plans = [(mode, guided, search(training, train_errors, columns, guided, mode, seed))
                 for mode in ('first', 'uniform') for guided in (False, True)]
        # Для данного разбиения все списки уже зафиксированы.
        validation, check_errors = features.take(check), errors.take(check)
        for mode, guided, rules in plans:
            measurements = [measure(validation, check_errors, rule) for rule in rules]
            for m in LIMITS:
                counts = Counter(decision(dict(PLAN, m=m), 'segment', v, 'independent')['status']
                                 for v in measurements[:m])
                rows.append(dict(seed=seed, picker=mode, guided=guided, limit=m,
                                 passed=counts['порог пройден'], insufficient=counts['недостаточно данных']))
    return dict(f1_sha256=checksum, training=len(learn), validation=len(check), slots=SLOTS, runs=rows)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('archive', type=Path)
    cli.add_argument('--output', type=Path, default=ROOT/'tmp/f2/benchmark.json')
    args = cli.parse_args()
    result = benchmark(args.archive)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    for mode in ('first', 'uniform'):
        for m in LIMITS:
            for guided in (False, True):
                cases = [r for r in result['runs'] if (r['picker'], r['limit'], r['guided']) == (mode, m, guided)]
                print(mode, m, 'guided' if guided else 'control', 'passed', sum(r['passed'] for r in cases),
                      'insufficient', sum(r['insufficient'] for r in cases), 'of', len(cases)*m)

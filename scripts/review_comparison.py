"""Вклад замены и независимый случайный поиск. Только локальные файлы, без генерации."""

import argparse
import csv
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from math import ceil
from pathlib import Path
from random import Random
from statistics import mean, stdev
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/portfolio/BlindSpot'
BASE = ROOT / 'experiments/portfolio'
OUT = ROOT / 'docs/evidence/22-review-comparison'
TASKS = ('credit-default', 'letter-recognition', 'shopper-intent')
SEEDS = range(1000, 1020)
PLAN = dict(method='clopper-pearson-bonferroni-v2', metric='accuracy', threshold=.05,
            alpha=.05, min_group=50, m=10)
PIN = 'c068a0ba68047fc604701a238a41b459b66d5342fd5a85af63c553a10cf970b4'
sys.path.insert(0, str(ROOT / 'src'))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def write_rows(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def mask(table, rule):
    from blindspot.segment_search import _mask
    return _mask(table, rule).to_numpy(zero_copy_only=False)


def load(name, part):
    """Оценка классификатора только для указанной части."""
    import numpy as np
    from blindspot.adapters.base import open_model, predict
    from blindspot.datasets import split_rows
    from blindspot.input_table import read_table

    folder = DATA / name
    location = BASE / 'controls' / (name + '.json')
    sealed = json.loads((BASE / 'sealed.json').read_bytes())
    frozen = BASE / 'frozen.sha256'
    check(digest(frozen) == sealed['controls_sha256'] and
          digest(location) + '  ' + str(location.relative_to(ROOT)) in frozen.read_text().splitlines(),
          'Изменился контроль')
    control = json.loads(location.read_bytes())
    check(all(digest(folder / file) == pin for file, pin in control['hashes'].items()), 'Изменились входы')
    check(dict(control['criterion'], m=10) == PLAN and control['seed'] == 271831, 'Профиль')
    passport = json.loads((folder / 'passport.json').read_bytes())
    check(passport['dependence'] == 'independent', 'Проверить тип данных')
    whole = read_table(folder, passport)
    a, b = split_rows(whole, passport, control['seed'])
    check(len(set(a) | set(b)) == len(whole) == len(a) + len(b), 'Ошибка разбиения')
    table = whole.take(a if part == 'F1' else b)
    session = open_model(folder / 'model.onnx', passport)
    target = next(c['name'] for c in passport['columns'] if c['role'] == 'target')
    wrong = np.array(predict(session, passport, table.to_pylist())) != table[target].to_numpy()
    return table, wrong, passport, control


def independent(table, passport, seed):
    """Здесь нет доступа к ошибкам, меткам и планам BlindSpot."""
    import numpy as np

    rng = Random(seed)
    seen = set()

    def allowed(group):
        size = int(group.sum())
        key = np.packbits(group).tobytes()
        if min(size, len(group) - size) < 97 or key in seen:
            return False
        seen.add(key)
        return True

    atoms = []
    for column in passport['columns']:
        if column['role'] != 'feature':
            continue
        name = column['name']
        x = table[name].to_numpy()
        if 'categories' in column or column['type'] == 'boolean':
            items = [('eq', value) for value in np.unique(x).tolist()]
        else:
            method = 'nearest' if column['type'] == 'integer' else 'linear'
            values = np.unique(np.quantile(x, [.25, .5, .75], method=method)).tolist()
            items = [(op, value) for value in values for op in ['le', 'ge', 'eq']
                     if op != 'eq' or np.any(x == value)]
        for op, value in items:
            rule = dict(feature=name, op=op, value=value)
            group = mask(table, rule)
            if allowed(group):
                atoms.append((rule, group))

    rng.shuffle(atoms)
    rules = [atom for atom, _ in atoms[:19]]
    check(len(rules) == 19, 'Мало одиночных правил')
    # Запрет совпадения пары с одиночным правилом относится к выбранным 19.
    seen = {np.packbits(group).tobytes() for _, group in atoms[:19]}
    pairs = list(combinations(atoms, 2))
    rng.shuffle(pairs)
    for (a, left), (b, right) in pairs:
        if a['feature'] != b['feature'] and allowed(left & right):
            rules.append(dict(op='and', args=[a, b]))
            if len(rules) == 25:
                return rules
    raise ValueError('Мало пересечений')


def measures(group, wrong):
    n, k = int(group.sum()), int((~group).sum())
    inside = 1 - int(wrong[group].sum()) / n if n else None
    outside = 1 - int(wrong[~group].sum()) / k if k else None
    return dict(selected=n, reference=k, effect=outside-inside if min(n, k) else None,
                reference_accuracy=outside, measurements=[dict(metric='accuracy', value=inside)])


def rank(table, wrong, rules, features=None):
    import numpy as np
    from blindspot.candidates import ranked
    check(len(rules) == 25, 'Неравный бюджет')
    records, errors = [], {}
    for i, rule in enumerate(rules, 1):
        group = mask(table, rule)
        errors[i] = int.from_bytes(np.packbits(group & wrong).tobytes(), 'big')
        feature = features[i-1] if features else (rule['args'][-1] if rule['op'] == 'and' else rule)['feature']
        records.append(dict(status='completed', experiment_id=i, result=measures(group, wrong),
                            parameters=dict(kind='segment', feature=feature, parameters={}, rule=rule)))

    def select(**kwargs):
        chosen = ranked(records, 10, **kwargs)
        check(len(chosen) == 10, 'Неполный план')
        return [r['experiment_id'] for r in chosen]

    return dict(rules=rules, effects=[x['result']['effect'] for x in records],
                drop=select(), coverage=select(error_masks=errors, threshold=.05))


def freeze(name):
    from blindspot.knowledge import _json
    t, wrong, passport, control = load(name, 'F1')
    arms = {}
    features = passport['features']
    # Независимые планы строятся до чтения журнала Qwen.
    for seed in SEEDS:
        rules = independent(t.select(features), passport, seed)
        result = rank(t, wrong, rules)
        result.pop('coverage')
        arms[f'random_{seed}'] = result
    local = control['f1']
    check(sum(x['rule']['op'] == 'and' for x in local) == 6, 'Изменился состав контроля')
    base = rank(t, wrong, [x['rule'] for x in local])
    check(base['coverage'] == control['plans_by_f1_count']['25'] and
          all(abs(effect-x['effect']) < 1e-12 for effect, x in zip(base['effects'], local)), 'Локальный план')
    arms['local'] = base
    log = json.loads((ROOT / 'exports/portfolio' / name / 'o2.json').read_bytes())
    original = log['confirmation']['plan']
    pin = json.loads((BASE / 'sealed.json').read_bytes())['studies'][name]['plan']
    check(sha256(_json(original).encode()).hexdigest() == pin and
          all(original[k] == v for k, v in PLAN.items()), 'Контрольная сумма плана Qwen')
    records = [r for r in log['published'] if r['status'] == 'completed']
    positions = {r['experiment_id']: i for i, r in enumerate(records, 1)}
    model = rank(t, wrong, [r['parameters']['rule'] for r in records],
                 [r['parameters']['feature'] for r in records])
    check(model['coverage'] == [positions[x['id']] for x in original['candidates']] and
          all(abs(effect-r['result']['effect']) < 1e-12 for effect, r in zip(model['effects'], records)),
          'План Qwen')
    arms['qwen'] = model
    return arms


def score(name, plans):
    import numpy as np
    from blindspot.confirmation import decision

    t, wrong, _, _ = load(name, 'F2')
    order = list(range(len(t)))
    Random(314159).shuffle(order)
    rows, budgets = [], []
    for source, data in plans.items():
        for method in ('drop', 'coverage'):
            if method not in data:
                continue
            seen = np.zeros_like(wrong)
            passed = np.zeros_like(wrong)
            first = np.full(len(t), 11, dtype=int)
            parts = []
            for i, idx in enumerate(data[method], 1):
                rule = data['rules'][idx-1]
                group = mask(t, rule)
                stats = measures(group, wrong)
                result = decision(PLAN, 'segment', stats, 'independent')
                new = group & ~seen
                first[new] = i
                seen |= group
                if result['status'] == 'подтверждено':
                    passed |= group
                parts.append((int(new.sum()), int((new & wrong).sum())))
                rows.append(dict(dataset=name, source=source, method=method, rank=i, f1_id=idx,
                                 rows=stats['selected'], errors=int(wrong[group].sum()),
                                 new_rows=parts[-1][0], new_errors=parts[-1][1],
                                 effect=stats['effect'], lower=result['lower'], adjusted_p=result.get('adjusted_p'),
                                 status=result['status'], passed_rows=int(passed.sum()),
                                 passed_errors=int(wrong[passed].sum())))
            # Устойчивое упорядочение сохраняет общую перестановку внутри групп.
            audit = wrong[sorted(order, key=first.__getitem__)].cumsum()
            for b in [100, *(ceil(len(t)*k/4) for k in (1, 2, 3, 4))]:
                budgets.append(dict(dataset=name, source=source, method=method, n=len(t),
                                    errors=int(wrong.sum()), budget=b, observed=int(audit[b-1])))
    return rows, budgets


def expected(parts, n, errors, budget):
    """Вклад очередной непересекающейся части в среднее при случайном отборе."""
    left = budget
    total = Fraction()
    n0 = n - sum(a for a, _ in parts)
    e0 = errors - sum(b for _, b in parts)
    for count, bad in parts + [(n0, e0)]:
        check(0 <= bad <= count, 'Нарушение границ счётчиков')
        if count > 0:
            take = min(left, count)
            total += Fraction(take * bad, count)
            left -= take
    check(left == 0 and (budget < n or total == errors), 'Неполный обход F2')
    return float(total), max(0, budget-(n-n0))


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def summarize(source, dest):
    """Пересчёт по счётчикам без доступа к исходным строкам. Стандартная библиотека."""
    groups = read_csv(source / 'groups.csv')
    observed = read_csv(source / 'observed.csv')
    frozen = json.loads((source / 'plans.json').read_bytes())
    archived = read_csv(BASE / 'results/groups.csv')
    prefixes, budgets = [], []
    for name in TASKS:
        for arm in ('local', 'qwen', *(f'random_{s}' for s in SEEDS)):
            model = frozen[name][arm]
            for method in (['drop', 'coverage'] if arm in ('local', 'qwen') else ['drop']):
                key = dict(dataset=name, source=arm, method=method)

                def matches(item):
                    return all(item[k] == value for k, value in key.items())

                group = list(filter(matches, groups))
                check([int(g['rank']) for g in group] == list(range(1, 11)) and
                      [int(g['f1_id']) for g in group] == model[method], 'Не совпали позиции')
                if method == 'coverage':
                    label = {'local': 'control', 'qwen': 'agents'}[arm]
                    saved = [r for r in archived if r['dataset'] == name and r['arm'] == label]
                    check(len(saved) == 10 and all(g[k] == a[k] for g, a in zip(group, saved)
                          for k in ('rows', 'errors', 'new_rows', 'new_errors', 'status')),
                          'Изменились исходные показатели F2')
                parts = [(int(g['new_rows']), int(g['new_errors'])) for g in group]
                run = list(filter(matches, observed))
                n, errors = int(run[0]['n']), int(run[0]['errors'])
                check([int(r['budget']) for r in run] == [100, *(ceil(n*k/4) for k in (1, 2, 3, 4))],
                      'Изменились бюджеты строк')
                for k in (1, 5, 8, 10):
                    count = sum(a for a, _ in parts[:k])
                    bad = sum(b for _, b in parts[:k])
                    prefixes.append(dict(**key, groups=k, rows=count, errors=bad,
                                         rate=bad/count if count else None, coverage=bad/errors,
                                         passed=sum(g['status'] == 'подтверждено' for g in group[:k]),
                                         passed_rows=int(group[k-1]['passed_rows']),
                                         passed_errors=int(group[k-1]['passed_errors'])))
                previous = 0
                for r in run:
                    b, actual = int(r['budget']), int(r['observed'])
                    value, extra = expected(parts, n, errors, b)
                    check(previous <= actual <= min(b, errors) and (b < n or actual == errors),
                          'Неверное число ошибок')
                    previous = actual
                    budgets.append(dict(**key, budget=b, outside=extra, observed=actual, rate=actual/b,
                                        coverage=actual/errors, expected=value, expected_rate=value/b,
                                        expected_coverage=value/errors))
    check(len(budgets) == len(observed) == 360 and len(groups) == 720, 'Не все планы проверены')
    write_rows(dest / 'prefixes.csv', prefixes)
    write_rows(dest / 'budgets.csv', budgets)
    summary = []
    for name in TASKS:
        for rows, column, fields in [(budgets, 'budget', ('expected', 'expected_rate', 'observed', 'outside')),
                                      (prefixes, 'groups', ('rows', 'errors', 'rate', 'coverage', 'passed', 'passed_errors'))]:
            subset = [x for x in rows if x['dataset'] == name and x['source'].startswith('random_')]
            for count in sorted({x[column] for x in subset}):
                for metric in fields:
                    values = [x[metric] for x in subset if x[column] == count]
                    check(len(values) == len(SEEDS), 'Число случайных планов')
                    summary.append(dict(dataset=name, unit=column, size=count, metric=metric,
                                        mean=mean(values), sd=stdev(values), minimum=min(values), maximum=max(values)))
    write_rows(dest / 'random.csv', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['freeze', 'evaluate', 'recount'])
    parser.add_argument('output', type=Path, help='Пустой каталог результатов или каталог с планами для evaluate')
    args = parser.parse_args()
    dest = args.output
    check(digest(OUT / 'protocol.md') == PIN, 'Изменился протокол')
    dest.mkdir(parents=True, exist_ok=True)
    if args.mode == 'evaluate':
        check(set(x.name for x in dest.iterdir()) == {'plans.json'}, 'Нужен каталог только с планами')
        check(digest(dest / 'plans.json') == '54455d58b7f0198e72197f5686350191e8661b1ec230bdee3f247c6fee558e9e',
              'Не совпадают планы для пересчёта')
        frozen = json.loads((dest / 'plans.json').read_bytes())
        groups, budgets = [], []
        for name in TASKS:
            g, b = score(name, frozen[name])
            groups.extend(g)
            budgets.extend(b)
        write_rows(dest / 'groups.csv', groups)
        write_rows(dest / 'observed.csv', budgets)
        summarize(dest, dest)
    else:
        check(not any(dest.iterdir()), 'Используйте пустой каталог')
        if args.mode == 'freeze':
            write_json(dest / 'plans.json', {name: freeze(name) for name in TASKS})
            print('SHA-256', digest(dest / 'plans.json'))
        else:
            summarize(OUT, dest)


if __name__ == '__main__':
    main()

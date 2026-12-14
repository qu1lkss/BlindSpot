"""Парная проверка планировщика на независимых генерациях ошибок классификации.
F2 создаётся после фиксации всех планов. Сеть, веса и ответы LLM не нужны.
"""
import argparse
import csv
import hashlib
import random
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from blindspot import segment_search as search
from blindspot.candidates import ranked
from blindspot.confirmation import decision
from blindspot.f2_statistics import METHOD, SIGNAL
from blindspot.knowledge import _json

FAMILIES = ('tail', 'two_tails', 'middle', 'category', 'joint', 'two_causes', 'copies',
            'xor', 'null', 'shift')
BUDGET = 10
PLAN = dict(m=5, min_group=50, threshold=.05, alpha=.05, method=METHOD)
MINIMUM = search.planning_minimum(50, .6, 3000)
METHODS = ('fixed', 'univariate', 'v4-first', 'v5-first', 'v6-first', 'v4-sample', 'v5-sample', 'v6-sample')


def draw(family, seed, *, holdout):
    """Симулируем признаки и индикаторы ошибок уже обученного классификатора."""
    settings = np.random.default_rng(seed)
    names = settings.permutation(20)
    sign = settings.choice([-1, 1])
    category = settings.integers(0, 8)
    size = 2000 if holdout else 3000
    rng = np.random.default_rng([seed, int(holdout), FAMILIES.index(family)])
    values = [rng.normal(size=size) for _ in range(12)]
    values.extend(rng.integers(0, 8, size) for _ in range(8))
    x, y, c = sign * values[0], values[1], values[12]
    if family == 'copies':
        values[2:6] = [values[0]] * 4
    if family == 'middle':
        values[0] = np.clip(np.rint(x), -2, 2).astype('int64')
    regions = {
        'tail': [x > .67449], 'two_tails': [x > .67449, x < -.67449],
        'middle': [values[0] == 0], 'category': [c == category],
        'joint': [(x > 0) & (y < 0)], 'two_causes': [x > .67449, c == category],
        'copies': [x > .67449, y < -.67449],
        'xor': [(x > 0) & (y < 0), (x <= 0) & (y >= 0)],
        'null': [], 'shift': [] if holdout else [x > .67449]
    }[family]
    risk = np.logical_or.reduce(regions) if regions else np.zeros(size, dtype=bool)
    errors = rng.random(size) < (.07 + .29 * risk)
    columns, data = {}, {}
    for i, key in enumerate(names):
        name = f'x{key:02d}'
        data[name] = values[i]
        columns[name] = dict(name=name, type='integer' if values[i].dtype.kind=='i' else 'number')
        if i >= 12:
            columns[name]['categories'] = list(range(8))
    return pa.table({k: data[k] for k in sorted(data)}), columns, errors, regions


def score(data, errors, rule):
    mask = search._mask(data, rule).to_numpy(zero_copy_only=False)
    n, k = int(mask.sum()), int((~mask).sum())
    after = float((~errors[mask]).mean()) if n else None
    before = float((~errors[~mask]).mean()) if k else None
    return mask, dict(selected=n, reference=k, effect=before-after if n and k else None,
                      reference_accuracy=before, measurements=[dict(metric='accuracy', value=after)])


def controls(data, columns, wrong, method):
    # Фиксированный контроль не использует ошибки при выборе условий.
    options = []
    for name in data.column_names:
        menu = search.single_choices(data[name], columns[name], MINIMUM)
        if method == 'fixed':
            rule = menu[0]['rule']
            options.append((0., name, rule))
        else:
            phi, focus = search.distribution_signal(data[name], wrong, menu, PLAN['min_group'])
            options.append((-phi, name, menu[focus[0] if focus else 0]['rule']))
    return [rule for _, _, rule in sorted(options)[:BUDGET]]


def propose(data, columns, wrong, records, method, rng):
    step = search.next_segment(data, columns, records, set(), MINIMUM, BUDGET,
                               errors=wrong, min_group=50, threshold=.05, strategy='segments-'+method[:2])
    name, ids = step['feature'], step['segment_ids']
    if ids:
        menu = search.pair_choices(data, [records[i]['parameters']['rule'] for i in ids], MINIMUM)
    else:
        menu = search.single_choices(data[name], columns[name], MINIMUM)
        if 'focus' in step:
            menu = [menu[i] for i in step['focus']]
    rules = [r['parameters']['rule'] for r in records if r['result']['effect'] > PLAN['threshold']]
    if rules:
        search.add_outside_counts(data, rules, menu, search._explore(r['parameters'] for r in records))
    return (rng.choice(menu) if method.endswith('sample') else menu[0])['rule']


def freeze(data, columns, errors, seed, method):
    wrong = pa.array(errors)
    records, masks, groups = [], {}, set()
    rng = random.Random(seed)
    fixed = controls(data, columns, wrong, method) if method in ('fixed', 'univariate') else None
    for index in range(BUDGET):
        rule = fixed[index] if fixed else propose(data, columns, wrong, records, method, rng)
        group, stats = score(data, errors, rule)
        assert min(stats['selected'], stats['reference']) >= MINIMUM
        groups.add(np.packbits(group).tobytes())
        masks[index] = int.from_bytes(np.packbits(group & errors).tobytes(), 'little')
        spec = dict(kind='segment', feature=rule.get('args', [rule])[0]['feature'], rule=rule, parameters={})
        records.append(dict(status='completed', experiment_id=index, parameters=spec, proposal=spec, result=stats))
    chosen = ranked(records, PLAN['m'], error_masks=masks, threshold=PLAN['threshold'])
    assert len(chosen) == PLAN['m']
    return [r['parameters']['rule'] for r in chosen], BUDGET-len(groups)


def evaluate(data, errors, regions, rules):
    confirmed, signals, missing = [], 0, 0
    for rule in rules:
        mask, stats = score(data, errors, rule)
        status = decision(PLAN, 'segment', stats, 'independent')['status']
        if status == 'подтверждено':
            confirmed.append(mask)
        signals += status == SIGNAL
        missing += status == 'недостаточно данных'
    best = [max((float((m & r).sum() / (m | r).sum()) for m in confirmed), default=0.) for r in regions]
    return dict(passed=len(confirmed), signal=signals, missing=missing, targets=len(regions),
                found=sum(s >= .5 for s in best), overlap=round(float(np.mean(best)), 6) if best else '')


def compare(family, seed):
    data, columns, wrong, _ = draw(family, seed, holdout=False)
    plans = {method: freeze(data, columns, wrong, seed, method) for method in METHODS}
    frozen = {k: hashlib.sha256(_json(v[0]).encode()).hexdigest() for k, v in plans.items()}
    control, _, errors, regions = draw(family, seed, holdout=True)
    for method, (rules, duplicates) in plans.items():
        yield dict(family=family, seed=seed, method=method, f1=BUDGET, duplicates=duplicates,
                   f2=len(rules), **evaluate(control, errors, regions, rules), sha256=frozen[method])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=96000)
    parser.add_argument('--count', type=int, default=24)
    args = parser.parse_args()
    writer = None
    for seed in range(args.start, args.start+args.count):
        for family in FAMILIES:
            for row in compare(family, seed):
                if writer is None:
                    writer = csv.DictWriter(sys.stdout, fieldnames=row.keys(), lineterminator='\n')
                    writer.writeheader()
                writer.writerow(row)
            sys.stdout.flush()


if __name__ == '__main__':
    main()

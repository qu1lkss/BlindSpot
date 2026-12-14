"""Сравнить сохранённый поиск BlindSpot и фиксированные проверки без вызовов LLM."""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import io
import json
from pathlib import Path
import random
import sys
from zipfile import ZipFile

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from blindspot.adapters.base import open_model, predict
from blindspot.candidates import ranked
from blindspot.confirmation import decision
from blindspot.datasets import split_rows
from blindspot.knowledge import _json
from blindspot.search_features import _segment_support, segment_options
from blindspot.storage import digest

SEED, BUDGET, SAMPLES = 42, 18, 10_000
PLAN = dict(metric='accuracy', method='hoeffding-bonferroni', mode='exploratory',
            m=5, min_group=50, threshold=.05, alpha=.05)
OPS = {'eq': np.equal, 'le': np.less_equal, 'ge': np.greater_equal}
PROTOCOL = ROOT / 'docs/evidence/11-credit-comparison/protocol.md'


def require(ok, message):
    if not ok:
        raise ValueError(message)


def fingerprint(value):
    return sha256(_json(value).encode()).hexdigest()


def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def as_rule(key):
    if key[1] == 'and':
        return {'op': 'and', 'args': [as_rule(term) for term in key[2]]}
    return dict(zip(('feature', 'op', 'value'), key, strict=True))


def as_key(rule, feature=None):
    if rule['op'] == 'and':
        terms = tuple(as_key(term) for term in sorted(rule['args'], key=_json))
        require(len(terms) == 2 and all(t[1] in OPS for t in terms), 'Ожидалась пара условий')
        return feature or terms[0][0], 'and', terms
    return rule['feature'], rule['op'], rule['value']


def spec_key(spec):
    return as_key(spec['rule'], spec['feature'])


def mask(table, key):
    name, op, value = key
    if op == 'and':
        return mask(table, value[0]) & mask(table, value[1])
    return OPS[op](table[name].to_numpy(), value)


def fixed_rules(features, passport, budget=BUDGET):
    """Выбор по распределению признаков, без доступа к ответам модели или цели."""
    columns = {c['name']: c for c in passport['columns']}
    order = sorted(passport['features'], key=lambda n: -_segment_support(features[n], columns[n]))
    fixed = {'median': [], 'lower': [], 'upper': []}
    pool = []
    for name in order:
        col, desc = features[name], columns[name]
        ops, values = segment_options(col, desc)
        for op in ops:
            for val in values:
                rule = (name, op, val if 'categories' in desc else float(val))
                n = int(mask(features, rule).sum())
                if min(n, len(col) - n) >= PLAN['min_group']:
                    pool.append(rule)
        if len(fixed['median']) == budget:
            continue
        if 'categories' in desc:
            counts = Counter(col.to_pylist())
            choices = [(name, 'eq', max(values, key=counts.get))] * 3
        else:
            q1, q2, q3 = pc.quantile(col, q=[.25, .5, .75], interpolation='nearest').to_pylist()
            choices = [(name, 'le', float(q2)), (name, 'le', float(q1)), (name, 'ge', float(q3))]
        for rules, key in zip(fixed.values(), choices, strict=True):
            require(key in pool, f'Недостаточный размер группы для {key}')
            rules.append(key)
    require(len(fixed['median']) == budget, 'Недостаточно признаков')
    return fixed, pool


def random_rules(pool, samples=SAMPLES, budget=BUDGET):
    rng = random.Random(SEED)
    for _ in range(samples):
        yield rng.sample(pool, budget)


def measure(table, correct, key):
    group = mask(table, key)
    n = int(group.sum())
    k = len(group) - n
    hits = int(correct[group].sum())
    other = int(correct.sum()) - hits
    return dict(selected=n, reference=k, accuracy=hits/n if n else None,
                reference_accuracy=other/k if k else None,
                effect=other/k - hits/n if n and k else None)


def passes(score, plan=PLAN):
    status = decision(plan, 'segment', score, 'independent')['status']
    return status in ('подтверждено', 'порог пройден')


def top(keys, scores, limit=PLAN['m']):
    records = [dict(status='completed', result=scores[key], key=key,
                    parameters=dict(kind='segment', feature=key[0], rule=as_rule(key), parameters={}))
               for key in keys]
    return [record['key'] for record in ranked(records, limit)]


def verify_score(score, saved):
    for field in ('selected', 'reference', 'effect', 'reference_accuracy'):
        require(score[field] == saved[field], f'Расхождение с журналом в поле {field}')


def predict_correct(model, passport, table):
    labels = np.asarray(predict(model, passport, table.to_pylist()))
    return labels == table['target'].to_numpy()


def make_plan(archive, bundle):
    # Эта фаза не читает data.parquet, заключение O1 или журнал с результатами F2.
    manifest = json.loads(archive.read('manifest.json'))

    def read(name):
        data = archive.read(name)
        require(sha256(data).hexdigest() == manifest['files'][name], f'Ошибка SHA-256 для {name}')
        return data

    passport = json.loads(read('prepared/search/passport.json'))
    require(passport['dependence'] == 'independent', 'Нужны независимые наблюдения')
    require(read('prepared/search/model.onnx') == (bundle/'model.onnx').read_bytes(), 'Другая модель')
    require(read('prepared/search/methods.json') == (bundle/'methods.json').read_bytes(), 'Другие методы')
    search = pq.ParquetFile(io.BytesIO(read('prepared/search/f1.parquet'))).read()
    require(len(search) == 4500, 'Ожидалось 4500 строк в F1')
    fixed, pool = fixed_rules(search.select(passport['features']), passport)
    records = json.loads(read('experiments.json'))
    require(all(r['status'] == 'completed' and r['parameters']['kind'] == 'segment'
                and r['parameters']['seed'] == SEED for r in records), 'Другой протокол поиска')
    actual = [as_key(r['parameters']['rule']) for r in records]
    require(len(actual) == len(set(actual)) == BUDGET and set(actual) <= set(pool), 'Другой бюджет или набор правил')
    model = open_model(bundle/'model.onnx', passport)
    correct = predict_correct(model, passport, search)
    draws = list(random_rules(pool))
    scores = {key: measure(search, correct, key) for key in pool}
    for key, record in zip(actual, records, strict=True):
        verify_score(scores[key], record['result'])
    # Сегменты не меняют признаки. Для всех планов переиспользуем одни прогнозы ONNX.
    random_shortlists = [top(keys, scores) for keys in draws]
    attempts = {'agents': actual, **fixed, 'random42': draws[0]}
    selected = {name: top(keys, scores) for name, keys in attempts.items()}
    frozen = dict(study=manifest['study'], protocol_sha256=digest(PROTOCOL), plan=PLAN, seed=SEED,
                  model_sha256=digest(bundle/'model.onnx'), f1_sha256=manifest['files']['prepared/search/f1.parquet'],
                  budget=BUDGET, pool_size=len(pool), samples=SAMPLES, random_plans_sha256=fingerprint(draws),
                  random_shortlists_sha256=fingerprint(random_shortlists), f1=attempts, f2=selected)
    return frozen, random_shortlists, scores, passport, search, model


def check_frozen(frozen, expected):
    require(fingerprint(frozen) == fingerprint(expected), 'План изменился. Пересчёт F2 остановлен.')


def export_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8') as output:
        writer = csv.DictWriter(output, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def plan_rows(groups, scores, *, confirm=False, plan=PLAN, describe=False):
    rows = []
    for name, rules in groups.items():
        for i, key in enumerate(rules, start=1):
            score = scores[key]
            rule = as_rule(key)
            if describe:
                from blindspot.conclusion import describe_rule
                rule = {'condition': describe_rule(rule)}
            row = dict(strategy=name, position=i, **rule, **score)
            if confirm:
                verdict = decision(plan, 'segment', score, 'independent')
                row.update(lower=verdict['lower'], status=verdict['status'])
            rows.append(row)
    return rows


def restore_split(bundle, search, passport, *, f2_rows=3000):
    metrics = json.loads((bundle.parent/'results/test.json').read_bytes())
    for filename in ('model.onnx', 'data.parquet'):
        require(digest(bundle/filename) == metrics['sha256'][filename], 'Файлы отличаются от теста модели')
    full = pq.ParquetFile(bundle/'data.parquet').read()
    left, right = split_rows(full, passport, SEED)
    require(full.take(left).equals(search), 'F1 не совпадает с архивом')
    require(len(right) == f2_rows and not set(left).intersection(right), 'Неверное разбиение')
    return full.take(right)


def validate_agent_run(journal, frozen, f2_scores):
    require(journal['study'] == frozen['study'], 'Журнал другого исследования')
    saved = journal['confirmation']
    plan = saved['plan']
    require(all(plan[k] == v for k, v in frozen['plan'].items()), 'Параметры F2 отличаются')
    require(fingerprint(plan) == saved['sha256'], 'Хеш плана BlindSpot отличается')
    candidates = {r['id']: spec_key(r['spec']) for r in plan['candidates']}
    require(list(candidates.values()) == frozen['f2']['agents'], 'Другие финалисты у агентов')
    require(Counter(r['candidate_id'] for r in saved['results']) == Counter(candidates.keys()),
            'Не хватает результатов F2')
    for row in saved['results']:
        score = f2_scores[candidates[row['candidate_id']]]
        verify_score(score, row['measurements'])
        verdict = decision(plan, 'segment', score, 'independent')
        require(row['status'] == verdict['status'] and row['lower'] == verdict['lower'], 'Решение F2 отличается')
    calls = journal['model_calls']
    require(len({c['id'] for c in calls}) == len(calls) and all(c['status'] == 'ok' for c in calls),
            'Неполный журнал вызовов')
    cost = sum(c['accounted_microrub'] for c in calls)
    require(journal['model_budget'] == dict(accounted_microrub=cost, calls_used=len(calls)), 'Неверная сумма')
    records = {r['decision_id']: r for r in journal['published']}
    completed = [r for r in records.values() if r['status'] == 'completed']
    require([spec_key(r['parameters']) for r in completed] == frozen['f1']['agents'],
            'Последовательность F1 не совпадает с журналом')
    followups = []
    for record in completed:
        parent = record['parameters'].get('parent')
        if parent:
            before = records[parent]
            followups.append(dict(previous=before['proposal']['rule'],
                                  previous_effect=(before.get('result') or {}).get('effect'),
                                  revised=record['parameters']['rule'], revised_effect=record['result']['effect']))
    return dict(calls=len(calls), roles=Counter(c['role'] for c in calls), cost_rub=cost/1e6,
                model=calls[0]['model_version'], proposals=Counter(r['status'] for r in journal['published']),
                call_window_seconds=round(max(c['finished'] for c in calls) - min(c['started'] for c in calls), 3),
                previous_plan_sha256=saved['sha256'], followups=followups)


def summarize(table, correct, keys, scores, plan=PLAN):
    hits = [key for key in keys if passes(scores[key], plan)]
    union = np.zeros(len(table), dtype=bool)
    for key in hits:
        union |= mask(table, key)
    return dict(passed=len(hits), rules=hits, covered=int(union.sum()), errors_inside=int((union & ~correct).sum()))


def evaluate(archive, bundle, out, frozen, shortlists, f1_scores, passport, search, model):
    check_frozen(frozen, json.loads((out/'plans.json').read_bytes()))
    # Только после сверки всех планов открываем контрольные строки и исходные результаты.
    holdout = restore_split(bundle, search, passport)
    correct = predict_correct(model, passport, holdout)
    selected = frozen['f2']
    required = {key for rules in [*selected.values(), *shortlists] for key in rules}
    scores = {key: measure(holdout, correct, key) for key in required}
    raw = archive.read('o2.json')
    require(sha256(raw).hexdigest() == json.loads(archive.read('manifest.json'))['files']['o2.json'],
            'Ошибка SHA-256 журнала')
    usage = validate_agent_run(json.loads(raw), frozen, scores)
    results = {}
    for name, keys in selected.items():
        attempts = frozen['f1'][name]
        result = summarize(holdout, correct, keys, scores)
        results[name] = dict(features=len({key[0] for key in attempts}),
                             passed_at_f1_positions=[attempts.index(key)+1 for key in result['rules']],
                             **result)
    # Многократные выборки правил оценивают чувствительность к способу поиска на тех же клиентах.
    passed = {key: passes(score) for key, score in scores.items()}
    counts = [sum(passed[key] for key in keys) for keys in shortlists]
    n_agent = results['agents']['passed']
    random_summary = dict(plans=len(counts), hits={i: counts.count(i) for i in range(PLAN['m']+1)},
                          mean=sum(counts)/len(counts), fewer=sum(v < n_agent for v in counts),
                          same=counts.count(n_agent), more=sum(v > n_agent for v in counts))
    export_csv(out/'f1.csv', plan_rows(frozen['f1'], f1_scores))
    export_csv(out/'f2.csv', plan_rows(selected, scores, confirm=True))
    summary = dict(mode='retrospective', plans_sha256=fingerprint(frozen), agent_run=usage,
                   data_sha256=digest(bundle/'data.parquet'), f2_rows=len(holdout), f2_correct=int(correct.sum()),
                   results=results, random=random_summary)
    save(out/'summary.json', summary)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['plan', 'evaluate'])
    parser.add_argument('--archive', type=Path, default=Path.home()/'Downloads/blindspot-o3.zip')
    parser.add_argument('--bundle', type=Path, default=ROOT/'data/portfolio/credit-default/blindspot')
    parser.add_argument('--out', type=Path, default=ROOT/'tmp/credit-comparison')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    with ZipFile(args.archive) as archive:
        state = make_plan(archive, args.bundle)
        if args.action == 'plan':
            frozen, _, scores, *_ = state
            path = args.out/'plans.json'
            if path.exists():
                check_frozen(frozen, json.loads(path.read_bytes()))
            else:
                save(path, frozen)
            export_csv(args.out/'f1.csv', plan_rows(frozen['f1'], scores))
            print(fingerprint(frozen))
        else:
            evaluate(archive, args.bundle, args.out, *state)


if __name__ == '__main__':
    main()

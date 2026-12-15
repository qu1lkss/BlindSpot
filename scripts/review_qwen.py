"""Сверка девяти запусков и стоимости по обезличенному журналу без запросов к сети."""
import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

from review_comparison import BASE, ROOT, TASKS, check, expected, read_csv, score, write_rows

OUT = ROOT/'docs/evidence/25-review-qwen'


def read_rows(name):
    with (OUT / name).open(encoding='utf-8-sig', newline='') as src:
        return list(csv.DictReader(src))


def summarize(plans, groups, charges):
    """Подсчёт уникальных ошибок и ожидаемого отбора по последовательным добавлениям."""
    check(len(groups) == 90, 'Ожидается 9 планов по 10 условий')
    original = [r for r in read_csv(BASE / 'results/groups.csv') if r['arm'] == 'agents']
    fields = ('dataset', 'rank', 'rows', 'errors', 'new_rows', 'new_errors', 'status')
    for g, o in zip((r for r in groups if r['source'] == '1'), original, strict=True):
        check(all(str(g[k]) == o[k] for k in fields), 'Расхождение с исходным журналом')
        for field in ('effect', 'lower', 'adjusted_p'):
            check(abs(float(g[field]) - float(o[field])) < 1e-12, field)
    for c in charges:
        if c['billing'] == 'usage':
            check(int(c['input_tokens'])*200 + int(c['output_tokens'])*300 == int(c['microrub']),
                  'Расхождение цены и счётчиков токенов')
        else:
            check(c['billing'] == 'upper' and c['status'] == 'connection_lost'
                  and c['launch'].startswith('interrupted-'), 'Неизвестный тип расхода')
    rows = []
    for task, total, errors in zip(TASKS, (3000, 1867, 1233), (557, 75, 275), strict=True):
        for num in ('1', '2', '3'):
            plan = plans[task][num]
            check(len(plan['rules']) == len(plan['effects']) == 25, 'Ожидается 25 измерений на F1')
            check(len(set(plan['coverage'])) == 10 and set(plan['coverage']) <= set(range(1, 26)),
                  'Требуются 10 разных номеров опытов')
            by_run = [r for r in groups if r['dataset'] == task and str(r['source']) == num]
            check([int(r['rank']) for r in by_run] == list(range(1, 11)), 'Нарушен порядок')
            check([int(r['f1_id']) for r in by_run] == plan['coverage'], 'Изменён план')
            parts = [(int(r['new_rows']), int(r['new_errors'])) for r in by_run]
            n, e = map(sum, zip(*parts))
            hit, outside = expected(parts, total, errors, 100)
            check(not outside, 'Для ста строк не хватило срезов')
            calls = [r for r in charges if r['task'] == task and r['launch'] == num]
            check(all(r['billing'] == 'usage' for r in calls), 'Не подтверждён расход полного запуска')
            amount = sum(int(r['microrub']) for r in calls)
            duration = sum(float(r['seconds']) for r in calls)
            check(0 < len(calls) <= 50 and duration <= plan['seconds']+1, 'Проверить время запуска')
            rows.append(dict(dataset=task, launch=num, trials=len(plan['rules']), union_rows=n, unique_errors=e,
                             errors_per_100=round(hit, 8), calls=len(calls), api_seconds=round(duration, 3),
                             search_seconds=round(plan['seconds'], 3), rub=amount/1_000_000))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--from-inputs', type=Path, help='Пересчитать F2 по локальным моделям и записать в новую папку')
    args = parser.parse_args()
    plans = json.loads((OUT/'plans.json').read_text(encoding='utf-8'))
    charges = read_rows('charges.csv')
    if args.from_inputs:
        dest = args.from_inputs
        dest.mkdir(exist_ok=False)
        groups = []
        for task in TASKS:
            results, _ = score(task, plans[task])
            for item in results:
                if item['status'] == 'подтверждено' and item['source'] != '1':
                    item['status'] = 'порог пройден'
            groups.extend(results)
        write_rows(dest/'groups.csv', groups)
    else:
        groups = read_rows('groups.csv')
    rows = summarize(plans, groups, charges)
    if args.from_inputs:
        write_rows(dest/'summary.csv', rows)
    else:
        check([{k: str(v) for k, v in x.items()} for x in rows] == read_rows('summary.csv'), 'Ошибка сводки')
    for task in TASKS:
        values = [r['errors_per_100'] for r in rows if r['dataset'] == task]
        print(task, values, 'mean', round(mean(values), 3), 'sd', round(stdev(values), 3))
    print('Среднее по всем задачам', round(mean(r['errors_per_100'] for r in rows), 4))
    print('Полные запуски, вызовы и рубли', sum(r['calls'] for r in rows), round(sum(r['rub'] for r in rows), 4))
    usage = sum(int(c['microrub']) for c in charges if c['launch'] != '1' and c['billing'] == 'usage')
    reserve = sum(int(c['microrub']) for c in charges if c['billing'] == 'upper')
    print('Новые обращения по счётчикам', usage/1e6, 'резерв без счётчиков', reserve/1e6)
    check((usage, reserve) == (164_610_100, 28_747_400), 'Суммы не совпадают с журналом повторов')


if __name__ == '__main__':
    main()

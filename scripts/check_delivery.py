"""Пересчёт результатов BlindSpot по открытым журналам на Python 3.13 без сети."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import csv
import json
import math
import sys

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / 'docs/evidence'
EXPERIMENT = EVIDENCE / '23-review-robustness'


def require(value, description):
    if not value:
        raise ValueError(description)


def match(x, y, field):
    require(math.isclose(x, float(y), rel_tol=1e-9, abs_tol=1e-10), f'{field} — {x} и {y}')


def check_files():
    manifests = [EVIDENCE / directory / 'checksums.sha256' for directory in (
        '22-review-comparison', '23-review-robustness', '24-review-ui', '25-review-qwen'
    )]
    entries = []
    for manifest in manifests:
        lines = manifest.read_text(encoding='utf-8').splitlines()
        require(lines, f'Пустая ведомость {manifest}')
        entries.extend(lines)
    for line in entries:
        pin, name = line.split('  ', 1)
        path = ROOT / name
        require(path.resolve().is_relative_to(ROOT) and path.is_file(), 'Нет файла ' + name)
        require(sha256(path.read_bytes()).hexdigest() == pin, 'Изменился файл ' + name)
    print('Сверены контрольные суммы файлов —', len(entries))


def check_metrics(m):
    a, b, c, d = (m[k] for k in ('tn', 'fp', 'fn', 'tp'))
    n = a+b+c+d
    checks = dict(n=n, precision=d/(d+b), recall=d/(d+c), f1=2*d/(2*d+b+c),
                  accuracy=(a+d)/n, fpr=b/(a+b), fnr=c/(c+d))
    for key, result in checks.items():
        match(result, m[key], key)


def cdf_coefficients(n, k):
    return [math.lgamma(n+1) - math.lgamma(i+1) - math.lgamma(n-i+1) for i in range(k+1)]


def bound(k, n, tail, upper):
    """Односторонняя точная граница через инверсию биномиальной функции распределения."""
    if upper and k == n:
        return 1.
    if not upper and k == 0:
        return 0.
    terms = cdf_coefficients(n, k if upper else k-1)
    target = tail if upper else 1-tail
    low, high = 0., 1.
    for _ in range(50):
        p = (low+high)/2
        a, b = math.log(p), math.log1p(-p)
        cdf = math.fsum(math.exp(c+i*a+(n-i)*b) for i, c in enumerate(terms))
        if cdf > target:
            low = p
        else:
            high = p
    return (low+high)/2


def hypergeom(n, errors, size):
    # Число способов выбрать группу с i ошибками из общего числа ошибок.
    counts = [math.comb(errors, i)*math.comb(n-errors, size-i) for i in range(min(size, errors)+1)]
    return counts, math.comb(n, size)


def table(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def check_credit(data):
    total, groups = data['f2'], data['groups']
    check_metrics(total)
    count = len(groups)
    require(count == data['family_size'] == 10, 'Размер плана')
    standardized = table(EXPERIMENT / 'standardized.csv')
    original = [r for r in table(ROOT / 'experiments/portfolio/results/groups.csv')
                if r['dataset'] == 'credit-default' and r['arm'] == 'agents']
    passed, standardized_passed = [], []
    for idx, (g, r, s) in enumerate(zip(groups, original, standardized, strict=True), 1):
        require(idx == g['rank'] == int(r['rank']) == int(s['rank']), 'Порядок срезов')
        left, right = g['group'], g['complement']
        for side in (left, right):
            check_metrics(side)
        for key in ('tn', 'fp', 'fn', 'tp', 'n'):
            require(total[key] == left[key]+right[key], 'Состав групп')
        bad, other = left['fp']+left['fn'], right['fp']+right['fn']
        n, k = left['n'], right['n']
        require((n, bad) == (int(r['rows']), int(r['errors'])), 'Исходные счётчики')
        effect = bad/n-other/k
        match(effect, r['effect'], 'Снижение точности')
        alpha = .05/(2*count)
        lower = bound(bad, n, alpha, False)-bound(other, k, alpha, True)
        match(lower, r['lower'], 'Основная граница')
        ways, denom = hypergeom(n+k, bad+other, n)
        adjusted = min(1, count*sum(ways[bad:])/denom)
        match(adjusted, r['adjusted_p'], 'Критерий Фишера')
        status = 'не подтверждено'
        if lower > .05:
            passed.append(idx)
            status = 'подтверждено'
        elif effect > .05 and adjusted <= .05:
            status = 'обнаружен сигнал'
        require(status == r['status'], 'Статус проверки')
        distributions = []
        standardized_effect = standardized_lower = 0.
        for error, correct in [('fp', 'tn'), ('fn', 'tp')]:
            a, b = left[error], right[error]
            size, outside = a+left[correct], b+right[correct]
            distributions.append(hypergeom(size+outside, a+b, size))
            w = (size+outside)/(n+k)
            delta = a/size-b/outside
            limit = bound(a, size, alpha/2, False)-bound(b, outside, alpha/2, True)
            for field, value in [('weight', w), ('effect', delta), ('lower', limit)]:
                match(value, s[error+'_'+field], error+'_'+field)
            standardized_effect += w*delta
            standardized_lower += w*limit
        match(standardized_effect, s['standardized'], 'Стандартизация')
        match(standardized_lower, s['lower'], 'Стандартизованная граница')
        require(str(standardized_lower > .05) == s['above'], 'Статус стандартизации')
        if standardized_lower > .05:
            standardized_passed.append(idx)
        (u, m), (v, j) = distributions
        p = sum(val*sum(v[max(0, bad-i):]) for i, val in enumerate(u))/(m*j)
        match(p, g['stratified_p'], 'Стратифицированный тест')
        match(min(1, count*p), g['bonferroni_p'], 'Поправка Бонферрони')
    print('Кредиты. Precision, recall, F1 —', *(round(total[k], 4) for k in ('precision', 'recall', 'f1')))
    print('Срезы кредитного плана Qwen с нижней границей выше 5 п. п. —', passed)
    print('После стандартизации по истинному классу —', standardized_passed)


def check_pairs(paired):
    m = paired['plan']['m']
    require(m == len(paired['scenarios']) == 2, 'Число парных сценариев')
    for s in paired['scenarios']:
        a, b, n = s['lost'], s['gained'], s['n']
        require(s['changed_ids'] == s['changed_labels'] == 0, 'Идентификаторы и метки')
        require(s['before_correct']-a+b == s['after_correct'], 'Согласованность пар')
        match((a-b)/n, s['drop'], 'Изменение точности')
        alpha = .05/(2*m)
        match(bound(a,n,alpha,False)-bound(b,n,alpha,True), s['lower'], 'Граница для пар')
        p = sum(math.comb(a+b, i) for i in range(a, a+b+1))/2**(a+b)
        match(min(1, p*m), s['adjusted_p'], 'Критерий Мак-Немара')
    print('Сверены два парных опыта по агрегированным счётчикам.')


def check_plans():
    sys.path.insert(0, str(ROOT / 'scripts'))
    import review_comparison as comparison
    with TemporaryDirectory() as folder:
        out = Path(folder)
        comparison.summarize(comparison.OUT, out)
        for name in ('prefixes.csv', 'budgets.csv', 'random.csv'):
            require((out/name).read_bytes() == (comparison.OUT/name).read_bytes(), name)
    print('Пересчитаны показатели 72 планов при пяти бюджетах отбора.')


if __name__ == '__main__':
    check_files()
    data = json.loads((EXPERIMENT/'results.json').read_bytes())
    check_credit(data['credit'])
    check_pairs(data['paired'])
    check_plans()
    import review_qwen
    review_qwen.main()
    print('Проверки пройдены.')
